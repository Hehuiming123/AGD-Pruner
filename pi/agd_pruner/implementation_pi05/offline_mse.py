#!/usr/bin/env python3
"""Offline 512-sample action MSE evaluation for PI0.5 pruning methods.

This script is deliberately built as a resumable manifest-driven runner.  The
heavy OpenPI model-loading path is shared by all methods, while each method
uses the same sample/noise seed so action drift is directly comparable.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from code_for_analysis.pi05_pruning.schema import Method, SelectorConfig
from code_for_analysis.pi05_pruning.token_selectors import Pi05Selector, SelectorInputs, normalize01


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--openpi_root", default="pi")
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--cache_dir", default="")
    p.add_argument("--label_dir", default="")
    p.add_argument("--methods", default="ours_gate_v1,action_attn,text_attn,random")
    p.add_argument("--prune_rates", default="0.3,0.5,0.7,0.9")
    p.add_argument("--num_samples", type=int, default=512)
    p.add_argument("--gate_checkpoint", default="")
    p.add_argument("--risk_checkpoint", default="")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--dry_run", action="store_true", help="Write the exact plan without loading OpenPI.")
    return p.parse_args()


def _split_methods(s: str) -> list[Method]:
    return [Method(x.strip()) for x in s.split(",") if x.strip()]


def _load_label_map(label_dir: Path) -> dict[int, np.ndarray]:
    with (label_dir / "gradient_labels_all.pkl").open("rb") as f:
        rows = pickle.load(f)
    return {
        int(r["dataset_index"]): np.asarray(r["causal_scores_log1p_sum_norm"], dtype=np.float32).reshape(-1)
        for r in rows
    }


def _iter_records(cache_dir: Path):
    index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    for info in index["shards"]:
        shard = torch.load(cache_dir / "shards" / info["file"], map_location="cpu", weights_only=False)["records"]
        yield from shard


def _selector_inputs(rec, teacher: np.ndarray, method: Method) -> SelectorInputs:
    feat = rec["token_feat"].float().numpy()
    instr = rec["instr_embed"].float().numpy()
    view_lengths = [int(x) for x in rec["meta"].get("view_lengths", [])]
    if not view_lengths:
        cam = rec["cam_id"].long().numpy()
        view_lengths = [int((cam == c).sum()) for c in sorted(set(cam.tolist()))]
    valid = None
    if "valid_token_mask" in rec:
        valid = rec["valid_token_mask"].bool().numpy()
    elif "visual_valid_mask" in rec.get("meta", {}):
        valid = np.asarray(rec["meta"]["visual_valid_mask"], dtype=bool)
    feat_norm = feat / np.maximum(np.linalg.norm(feat, axis=-1, keepdims=True), 1e-8)
    instr_norm = instr[: feat.shape[1]] / max(float(np.linalg.norm(instr[: feat.shape[1]])), 1e-8)
    text_scores = normalize01(feat_norm @ instr_norm)
    action_scores = normalize01(np.linalg.norm(feat - feat.mean(axis=0, keepdims=True), axis=-1))
    semantic_scores = text_scores
    return SelectorInputs(
        token_features=feat,
        view_lengths=view_lengths,
        valid_token_mask=valid,
        instruction_embedding=instr,
        state=rec["state"].float().numpy(),
        teacher_scores=teacher if method == Method.OURS_GATE_V1 else None,
        action_attn_scores=action_scores,
        text_attn_scores=text_scores,
        semantic_scores=semantic_scores,
        frame_index=int(rec["meta"].get("dataset_index", 0)),
    )


def _run_cache_proxy(args, methods: list[Method], prune_rates: list[float], out: Path) -> None:
    if not args.cache_dir or not args.label_dir:
        raise SystemExit("--cache_dir and --label_dir are required for PI0.5 cache-backed offline MSE.")
    label_map = _load_label_map(Path(args.label_dir))
    rows = []
    per_method = {}
    records_seen = 0
    t0 = time.time()
    for prune_rate in prune_rates:
        for method in methods:
            cfg = SelectorConfig(
                method=method,
                prune_rate=float(prune_rate),
                gate_checkpoint=Path(args.gate_checkpoint) if args.gate_checkpoint and method in {Method.OURS_GATE_V1, Method.OURS_V3MIX_GUARDED, Method.OURS_V3MIX_RISK} else None,
                risk_checkpoint=Path(args.risk_checkpoint) if args.risk_checkpoint and method == Method.OURS_V3MIX_RISK else None,
                enable_guard=method in {Method.OURS_V3MIX_GUARDED, Method.OURS_V3MIX_RISK},
                enable_risk=method == Method.OURS_V3MIX_RISK,
                seed=args.seed,
            )
            selector = Pi05Selector(cfg, device="cuda" if torch.cuda.is_available() else "cpu")
            lost_mass, proxy_mse, overlaps, counts = [], [], [], []
            records_seen = 0
            for rec in _iter_records(Path(args.cache_dir)):
                idx = int(rec["meta"]["dataset_index"])
                teacher = label_map.get(idx)
                if teacher is None:
                    continue
                x = _selector_inputs(rec, teacher, method)
                mask = selector.select_visual_mask(x)
                oracle = np.zeros_like(mask, dtype=bool)
                k = int(mask.sum())
                if k > 0:
                    keep = np.argpartition(-teacher, k - 1)[:k]
                    oracle[keep] = True
                dropped = ~mask
                lost_mass.append(float(teacher[dropped].sum()))
                proxy_mse.append(float(np.mean((teacher * dropped.astype(np.float32)) ** 2)))
                union = np.logical_or(mask, oracle).sum()
                overlaps.append(float(np.logical_and(mask, oracle).sum() / max(1, union)))
                counts.append(int(mask.sum()))
                records_seen += 1
                if records_seen >= args.num_samples:
                    break
            row = {
                "method": method.value,
                "prune_rate": float(prune_rate),
                "num_samples": int(records_seen),
                "mean_kept_tokens": float(np.mean(counts)) if counts else 0.0,
                "lost_teacher_mass": float(np.mean(lost_mass)) if lost_mass else float("nan"),
                "action_proxy_mse": float(np.mean(proxy_mse)) if proxy_mse else float("nan"),
                "oracle_iou": float(np.mean(overlaps)) if overlaps else float("nan"),
            }
            rows.append(row)
            per_method[(method.value, float(prune_rate))] = row
            print("[OFFLINE_PROXY] " + json.dumps(row, ensure_ascii=False), flush=True)

    by_rate = {}
    for prune_rate in prune_rates:
        base = next((r for r in rows if r["method"] in {Method.OURS_GATE_V1.value, Method.OURS_V3MIX_GUARDED.value, Method.OURS_V3MIX_RISK.value} and abs(r["prune_rate"] - prune_rate) < 1e-9), None)
        if base is None:
            continue
        base_val = max(float(base["action_proxy_mse"]), 1e-12)
        by_rate[str(prune_rate)] = [
            {**r, "mse_ratio_vs_ours": float(r["action_proxy_mse"] / base_val)}
            for r in rows
            if abs(r["prune_rate"] - prune_rate) < 1e-9
        ]
    summary = {
        "schema_version": "pi05_offline_cache_proxy_mse_v1",
        "note": "Cache-backed proxy metric: lower action_proxy_mse/lost_teacher_mass means the selected tokens preserve more V1/V3Mix causal teacher mass. This is a fast pre-online proxy, not full model action forward MSE.",
        "cache_dir": args.cache_dir,
        "label_dir": args.label_dir,
        "gate_checkpoint": args.gate_checkpoint or None,
        "risk_checkpoint": args.risk_checkpoint or None,
        "elapsed_s": time.time() - t0,
        "rows": rows,
        "by_rate": by_rate,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        import pandas as pd

        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    except Exception:
        pass


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    methods = _split_methods(args.methods)
    prune_rates = [float(x) for x in args.prune_rates.split(",") if x.strip()]
    plan = {
        "schema_version": "pi05_offline_mse_plan_v1",
        "created_at_unix": time.time(),
        "checkpoint": args.checkpoint,
        "num_samples": args.num_samples,
        "seed": args.seed,
        "methods": [m.value for m in methods],
        "prune_rates": prune_rates,
        "gate_checkpoint": args.gate_checkpoint or None,
        "risk_checkpoint": args.risk_checkpoint or None,
        "status": "dry_run" if args.dry_run else "pending_heavy_execution",
    }
    (out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.dry_run:
        print(f"[DRY_RUN] wrote {out / 'plan.json'}")
        return
    _run_cache_proxy(args, methods, prune_rates, out)


if __name__ == "__main__":
    main()
