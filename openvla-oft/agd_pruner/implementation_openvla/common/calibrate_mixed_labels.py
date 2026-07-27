#!/usr/bin/env python3
"""Calibration scan for mixed self/residual action-gradient labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.mixed_label_utils import rank_corr, robust01, topk_overlap
from causal_pruning.common.openvla_pruning_model import checkpoint_for_suite, OpenVLAPruningModel
from causal_pruning.common.rlds_utils import (
    expert_action_chunk,
    extract_step_payload,
    iter_rlds_episodes,
    sample_indices,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--samples_per_episode", type=int, default=20)
    p.add_argument("--max_states_per_suite", type=int, default=512)
    p.add_argument("--expert_norm_mode", choices=["q99", "bounds"], default="q99")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    return p.parse_args()


def label_entropy(x: np.ndarray) -> float:
    x = robust01(x)
    p = x / (float(x.sum()) + 1e-12)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log(p + 1e-12)).sum() / np.log(max(2, x.size)))


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_errors = []
    suite_summaries = {}

    for suite in args.suites:
        checkpoint_path = checkpoint_for_suite(suite, args.pretrained_checkpoint)
        model = OpenVLAPruningModel(
            pretrained_checkpoint=checkpoint_path,
            suite=suite,
            device=args.device,
            dtype=args.dtype,
            num_images_in_input=2,
            use_proprio=True,
        )
        action_stats = model.vla.norm_stats[model.cfg.unnorm_key]["action"]
        dataset_name, ds_path, ds = iter_rlds_episodes(args.data_dir, suite)
        rows = []
        failures = 0
        for ep_idx, episode in tqdm(enumerate(ds), desc=f"calib {suite}", dynamic_ncols=True):
            steps = list(episode["steps"])
            for step_idx in sample_indices(len(steps), args.samples_per_episode, 0, 0):
                if len(rows) >= int(args.max_states_per_suite):
                    break
                payload = extract_step_payload(steps[int(step_idx)])
                if payload is None:
                    failures += 1
                    continue
                expert = expert_action_chunk(steps, int(step_idx), model.chunk_len, action_stats, args.expert_norm_mode)
                try:
                    grad_self = model.gradient_scores(
                        payload["images"],
                        payload["instruction"],
                        payload["state"],
                        objective="self_l2_sum",
                        compute_attention=False,
                    )
                    grad_res = model.gradient_scores(
                        payload["images"],
                        payload["instruction"],
                        payload["state"],
                        objective="expert_residual_l2_sum",
                        expert_action_norm=expert["expert_action_norm"],
                        expert_valid_mask=expert["expert_action_valid_mask"],
                        compute_attention=False,
                    )
                    err = float(grad_res["objective_value"])
                    s_self = grad_self["causal_scores"]
                    s_res = grad_res["causal_scores"]
                    row = {
                        "suite": suite,
                        "episode_index": int(ep_idx),
                        "step_index": int(step_idx),
                        "residual_error": err,
                        "self_objective": float(grad_self["objective_value"]),
                        "rank_corr": rank_corr(s_self, s_res),
                        "overlap_keep_0.3": topk_overlap(s_self, s_res, 0.3),
                        "overlap_keep_0.1": topk_overlap(s_self, s_res, 0.1),
                        "entropy_self": label_entropy(s_self),
                        "entropy_residual": label_entropy(s_res),
                    }
                    rows.append(row)
                    all_errors.append(err)
                except Exception as exc:
                    failures += 1
                    print(f"[WARN] calib {suite} ep={ep_idx} step={int(step_idx)} failed: {exc}", flush=True)
                model.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if len(rows) >= int(args.max_states_per_suite):
                break

        errors = np.asarray([r["residual_error"] for r in rows], dtype=np.float64)
        suite_summary = {
            "suite": suite,
            "dataset_name": dataset_name,
            "rlds_path": ds_path,
            "num_samples": len(rows),
            "num_failures": int(failures),
            "residual_error_quantiles": {
                "q10": float(np.percentile(errors, 10)) if errors.size else 0.0,
                "q50": float(np.percentile(errors, 50)) if errors.size else 0.0,
                "q90": float(np.percentile(errors, 90)) if errors.size else 1.0,
                "q95": float(np.percentile(errors, 95)) if errors.size else 1.0,
            },
            "rank_corr_mean": float(np.mean([r["rank_corr"] for r in rows])) if rows else 0.0,
            "overlap_keep_0.3_mean": float(np.mean([r["overlap_keep_0.3"] for r in rows])) if rows else 0.0,
            "overlap_keep_0.1_mean": float(np.mean([r["overlap_keep_0.1"] for r in rows])) if rows else 0.0,
            "entropy_self_mean": float(np.mean([r["entropy_self"] for r in rows])) if rows else 0.0,
            "entropy_residual_mean": float(np.mean([r["entropy_residual"] for r in rows])) if rows else 0.0,
        }
        suite_summaries[suite] = suite_summary
        write_json(out_dir / f"calibration_{suite}.json", {"summary": suite_summary, "rows": rows})
        print(f"[CALIB_DONE] {suite}: {len(rows)} samples")

    all_errors_np = np.asarray(all_errors, dtype=np.float64)
    global_quantiles = {
        "q10": float(np.percentile(all_errors_np, 10)) if all_errors_np.size else 0.0,
        "q50": float(np.percentile(all_errors_np, 50)) if all_errors_np.size else 0.0,
        "q90": float(np.percentile(all_errors_np, 90)) if all_errors_np.size else 1.0,
        "q95": float(np.percentile(all_errors_np, 95)) if all_errors_np.size else 1.0,
    }
    summary = {
        "schema_version": "openvla_oft_mixed_label_calibration_v1",
        "max_states_per_suite": int(args.max_states_per_suite),
        "samples_per_episode": int(args.samples_per_episode),
        "expert_norm_mode": args.expert_norm_mode,
        "global_residual_error_quantiles": global_quantiles,
        "suite_summaries": suite_summaries,
        "recommended": {
            "lambda_max": 0.3,
            "mid_weight": 0.2,
            "outlier_weight": 0.05,
            "use_suite_quantiles": True,
        },
    }
    write_json(out_dir / "mixed_label_calibration_summary.json", summary)
    (out_dir / "DONE").write_text("done\n", encoding="utf-8")
    print(f"[CALIB_SUMMARY] {out_dir / 'mixed_label_calibration_summary.json'}")


if __name__ == "__main__":
    main()
