#!/usr/bin/env python3
"""Benchmark fixed phase/confidence safeguard selector overhead.

This script intentionally does not run the policy model or LIBERO simulation.
It uses existing stage-aware label/cache records to compare two same-budget
selectors:

  1. Gate + mass/view-adaptive budget.
  2. Gate + phase-aware budget + confidence/phase safeguard.

Because both selectors keep the exact same number of visual tokens, the
subsequent pre-LLM token-deleted model sees the same sequence length.  Thus the
model FLOPs are unchanged; only selector-side CPU/Python overhead can differ.
"""

from __future__ import annotations

import argparse
import json
import pickle
import statistics as stats
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.guarded_selector import (  # noqa: E402
    GuardedSelectorConfig,
    _phase_view_budgets,
    phase_confidence_repair_mask,
)
from causal_pruning.common.masks import make_cam_ids, view_adaptive_mask  # noqa: E402
from causal_pruning.common.render_anomaly_task_mask_diagnosis import (  # noqa: E402
    ABNORMAL_TASKS,
    group_by_task_episode,
    phase_info_from_record,
    select_with_budgets_np,
    synthetic_positions,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--label_dir",
        default="./outputs/openvla_oft_stageaware_v3mix_only_20260628_0605/labels/labels_v3mix",
    )
    p.add_argument(
        "--output_dir",
        default="./outputs/phase_safeguard_selector_benchmark_20260630",
    )
    p.add_argument("--keep_ratio", type=float, default=0.10)
    p.add_argument("--score_key", default="causal_scores_log1p_sum_norm")
    p.add_argument("--episodes_per_task", type=int, default=3)
    p.add_argument("--frames_per_episode", type=int, default=20)
    p.add_argument("--repeat", type=int, default=30)
    p.add_argument("--view_min_budget_share", type=float, default=0.40)
    p.add_argument("--view_max_budget_share", type=float, default=0.60)
    p.add_argument("--phase_min_prune_rate", type=float, default=0.85)
    p.add_argument("--phase_conf_low_threshold", type=float, default=0.42)
    p.add_argument("--phase_conf_high_threshold", type=float, default=0.62)
    p.add_argument("--phase_diversity_grid", type=int, default=4)
    p.add_argument("--phase_candidate_pool_ratio", type=float, default=3.0)
    p.add_argument("--phase_diversity_replace_low", type=float, default=0.02)
    p.add_argument("--phase_diversity_replace_high", type=float, default=0.10)
    p.add_argument("--phase_wrist_min_approach", type=float, default=0.40)
    p.add_argument("--phase_wrist_min_grasp", type=float, default=0.52)
    p.add_argument("--phase_wrist_min_transport", type=float, default=0.46)
    p.add_argument("--phase_wrist_min_place", type=float, default=0.45)
    p.add_argument("--phase_wrist_max", type=float, default=0.64)
    return p.parse_args()


def load_records(label_dir: Path, suite: str) -> list[dict]:
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
    with (label_dir / f"gradient_labels_{suite}.pkl").open("rb") as f:
        return pickle.load(f)


def pick_records(records: list[dict], max_frames: int) -> list[dict]:
    if len(records) <= max_frames:
        return list(records)
    idx = np.linspace(0, len(records) - 1, max_frames).round().astype(int)
    return [records[int(i)] for i in idx]


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q))


def main() -> None:
    args = parse_args()
    label_dir = Path(args.label_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = GuardedSelectorConfig(
        base_budget_policy="view_adaptive",
        view_min_budget_share=float(args.view_min_budget_share),
        view_max_budget_share=float(args.view_max_budget_share),
        enable_phase_confidence_repair=True,
        phase_min_prune_rate=float(args.phase_min_prune_rate),
        phase_conf_low_threshold=float(args.phase_conf_low_threshold),
        phase_conf_high_threshold=float(args.phase_conf_high_threshold),
        phase_diversity_grid=int(args.phase_diversity_grid),
        phase_candidate_pool_ratio=float(args.phase_candidate_pool_ratio),
        phase_diversity_replace_low=float(args.phase_diversity_replace_low),
        phase_diversity_replace_high=float(args.phase_diversity_replace_high),
        phase_wrist_min_approach=float(args.phase_wrist_min_approach),
        phase_wrist_min_grasp=float(args.phase_wrist_min_grasp),
        phase_wrist_min_transport=float(args.phase_wrist_min_transport),
        phase_wrist_min_place=float(args.phase_wrist_min_place),
        phase_wrist_max=float(args.phase_wrist_max),
    )

    rows = []
    for suite, task_ids in ABNORMAL_TASKS.items():
        grouped = group_by_task_episode(load_records(label_dir, suite))
        for task_id in task_ids:
            for ep in sorted(grouped.get(task_id, {}))[: int(args.episodes_per_task)]:
                ep_records = grouped[task_id][ep]
                max_step = max(int(r.get("step_index", 0)) for r in ep_records)
                for rec in pick_records(ep_records, int(args.frames_per_episode)):
                    rec = dict(rec)
                    rec["_episode_max_step"] = max_step
                    scores = np.asarray(rec[args.score_key], dtype=np.float32).reshape(-1)
                    cam = make_cam_ids(scores.size, num_cams=2)
                    pos = synthetic_positions(scores.size, num_cams=2)

                    mass_times = []
                    phase_times = []
                    mass_mask = None
                    phase_mask = None
                    phase_info_out = {}
                    for _ in range(max(1, int(args.repeat))):
                        t0 = time.perf_counter()
                        mass_mask = view_adaptive_mask(
                            scores,
                            float(args.keep_ratio),
                            cam,
                            min_budget_share=float(args.view_min_budget_share),
                            max_budget_share=float(args.view_max_budget_share),
                        ).astype(bool)
                        mass_times.append((time.perf_counter() - t0) * 1000.0)

                        t1 = time.perf_counter()
                        phase_info = phase_info_from_record(rec, enable_instruction_profile=False)
                        phase_budgets, _ = _phase_view_budgets(
                            scores,
                            cam,
                            int(mass_mask.sum()),
                            phase_info=phase_info,
                            config=cfg,
                            confidence=None,
                        )
                        phase_base = select_with_budgets_np(scores, cam, phase_budgets)
                        phase_mask, phase_info_out = phase_confidence_repair_mask(
                            phase_base,
                            scores,
                            float(args.keep_ratio),
                            cam,
                            pos,
                            phase_info=phase_info,
                            config=cfg,
                        )
                        phase_times.append((time.perf_counter() - t1) * 1000.0)

                    assert mass_mask is not None and phase_mask is not None
                    union = int(np.logical_or(mass_mask, phase_mask).sum())
                    inter = int(np.logical_and(mass_mask, phase_mask).sum())
                    rows.append(
                        {
                            "suite": suite,
                            "task_id": int(task_id),
                            "episode_index": int(ep),
                            "step_index": int(rec.get("step_index", -1)),
                            "n_vis_tokens": int(scores.size),
                            "mass_kept_tokens": int(mass_mask.sum()),
                            "phase_kept_tokens": int(phase_mask.sum()),
                            "same_token_count": bool(int(mass_mask.sum()) == int(phase_mask.sum())),
                            "agent_kept_mass": int(mass_mask[: scores.size // 2].sum()),
                            "wrist_kept_mass": int(mass_mask[scores.size // 2 :].sum()),
                            "agent_kept_phase": int(phase_mask[: scores.size // 2].sum()),
                            "wrist_kept_phase": int(phase_mask[scores.size // 2 :].sum()),
                            "mask_iou_mass_vs_phase": float(inter / max(1, union)),
                            "phase": str(phase_info_out.get("phase", "unknown")),
                            "phase_mode": str(phase_info_out.get("phase_confidence_mode", "unknown")),
                            "confidence": float(phase_info_out.get("confidence", 0.0)),
                            "phase_replaced": int(phase_info_out.get("structure_replaced", 0))
                            + int(phase_info_out.get("phase_diversity_replaced", 0)),
                            "mass_selector_ms_mean": float(stats.mean(mass_times)),
                            "phase_selector_ms_mean": float(stats.mean(phase_times)),
                            "extra_selector_ms_mean": float(stats.mean(phase_times) - stats.mean(mass_times)),
                            "mass_selector_ms_p95": pct(mass_times, 95),
                            "phase_selector_ms_p95": pct(phase_times, 95),
                        }
                    )

    same_count = [r["same_token_count"] for r in rows]
    mass_kept = [r["mass_kept_tokens"] for r in rows]
    phase_kept = [r["phase_kept_tokens"] for r in rows]
    summary = {
        "label_dir": str(label_dir),
        "keep_ratio": float(args.keep_ratio),
        "prune_rate": float(1.0 - args.keep_ratio),
        "num_records": len(rows),
        "all_same_token_count": bool(all(same_count)) if rows else False,
        "mean_n_vis_tokens": float(stats.mean([r["n_vis_tokens"] for r in rows])) if rows else 0.0,
        "mean_mass_kept_tokens": float(stats.mean(mass_kept)) if rows else 0.0,
        "mean_phase_kept_tokens": float(stats.mean(phase_kept)) if rows else 0.0,
        "mean_mask_iou_mass_vs_phase": float(stats.mean([r["mask_iou_mass_vs_phase"] for r in rows])) if rows else 0.0,
        "mean_phase_replaced": float(stats.mean([r["phase_replaced"] for r in rows])) if rows else 0.0,
        "mean_mass_selector_ms": float(stats.mean([r["mass_selector_ms_mean"] for r in rows])) if rows else 0.0,
        "mean_phase_selector_ms": float(stats.mean([r["phase_selector_ms_mean"] for r in rows])) if rows else 0.0,
        "mean_extra_selector_ms": float(stats.mean([r["extra_selector_ms_mean"] for r in rows])) if rows else 0.0,
        "p95_mass_selector_ms": pct([r["mass_selector_ms_mean"] for r in rows], 95),
        "p95_phase_selector_ms": pct([r["phase_selector_ms_mean"] for r in rows], 95),
        "reasoning": (
            "Model FLOPs are unchanged relative to Gate+mass because phase safeguard "
            "preserves the exact same kept-token count for every record; it only swaps "
            "which tokens occupy the fixed budget."
        ),
    }
    (out / "selector_rows.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    (out / "selector_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        "# Phase Safeguard Selector Benchmark",
        "",
        f"- records: {summary['num_records']}",
        f"- visual tokens: {summary['mean_n_vis_tokens']:.1f}",
        f"- kept tokens Gate+mass: {summary['mean_mass_kept_tokens']:.1f}",
        f"- kept tokens phase safeguard: {summary['mean_phase_kept_tokens']:.1f}",
        f"- all records same token count: {summary['all_same_token_count']}",
        f"- mean mask IoU mass vs phase: {summary['mean_mask_iou_mass_vs_phase']:.3f}",
        f"- mean replaced tokens: {summary['mean_phase_replaced']:.2f}",
        f"- selector ms Gate+mass: {summary['mean_mass_selector_ms']:.4f}",
        f"- selector ms phase safeguard: {summary['mean_phase_selector_ms']:.4f}",
        f"- extra selector ms: {summary['mean_extra_selector_ms']:.4f}",
        "",
        summary["reasoning"],
        "",
    ]
    (out / "selector_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(out / "selector_summary.md")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
