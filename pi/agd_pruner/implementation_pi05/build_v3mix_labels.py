#!/usr/bin/env python3
"""Build PI0.5 V3Mix labels from V1 and V2 all-record label files."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--v1_dir", required=True)
    p.add_argument("--v2_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--lambda_max", type=float, default=0.30)
    p.add_argument("--mid_weight", type=float, default=0.20)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def rank_norm(x: np.ndarray) -> np.ndarray:
    """Per-sample rank normalization [0, 1].  Robust to scale differences between
    V1 (self-action energy) and V2 (expert-residual) scores."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0)
    if x.size <= 1:
        return np.zeros_like(x, dtype=np.float32)
    order = np.argsort(np.argsort(x.astype(np.float64), kind="stable")).astype(np.float32)
    return order / max(float(order.max()), 1.0)


def main():
    args = parse_args()
    out = Path(args.output_dir)
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"{out} exists; pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    v1 = load(Path(args.v1_dir) / "gradient_labels_all.pkl")
    v2 = load(Path(args.v2_dir) / "gradient_labels_all.pkl")
    if len(v1) != len(v2):
        raise RuntimeError(f"V1/V2 length mismatch: {len(v1)} vs {len(v2)}")
    records = []
    for a, b in zip(v1, v2):
        if int(a["dataset_index"]) != int(b["dataset_index"]):
            raise RuntimeError("dataset_index mismatch")
        s1 = np.asarray(a["causal_scores_raw"], dtype=np.float32)
        s2 = np.asarray(b["causal_scores_raw"], dtype=np.float32)
        # Rank-normalize V1 and V2 independently BEFORE mixing, so neither
        # dominates due to raw numerical scale (V1 self-action energy >> V2
        # expert-residual).  Geometric-mean bonus uses raw product on the
        # rank-normalized scores.
        s1r = rank_norm(s1)
        s2r = rank_norm(s2)
        mix = (1.0 - args.lambda_max) * s1r + args.lambda_max * s2r
        mix = mix + args.mid_weight * np.sqrt(np.maximum(s1r * s2r, 0.0))
        # Final min-max + sum/log norms for downstream training
        raw = np.nan_to_num(np.asarray(mix, dtype=np.float32).reshape(-1), nan=0.0)
        raw -= float(raw.min())
        if float(raw.max()) > 1e-8:
            raw /= float(raw.max())
        sum_norm = raw / max(float(raw.sum()), 1e-8)
        log_norm = np.log1p(raw)
        log_norm = log_norm / max(float(log_norm.sum()), 1e-8)
        rec = dict(a)
        rec.update({
            "schema_version": "pi05_gradient_causal_v3mix_real_cache",
            "label_version": "v3mix",
            "label_type": "pi05_mixed_self_action_and_expert_residual_proxy",
            "objective": "mixed_v1_self_action_proxy_and_v2_expert_residual_proxy",
            "causal_scores_raw": raw,
            "causal_scores": raw,
            "causal_scores_sum_norm": sum_norm,
            "causal_scores_max_norm": raw / max(float(raw.max()), 1e-8),
            "causal_scores_log1p_sum_norm": log_norm,
            "causal_scores_self_raw": np.asarray(a.get("causal_scores_raw"), dtype=np.float32),
            "causal_scores_residual_raw": np.asarray(b.get("causal_scores_raw"), dtype=np.float32),
            "residual_objective_value": float(b.get("objective_value", 0.0)),
            "residual_error": float(b.get("objective_value", 0.0)),
            "source_v1_dir": str(args.v1_dir),
            "source_v2_dir": str(args.v2_dir),
            "lambda_max": float(args.lambda_max),
            "mid_weight": float(args.mid_weight),
            "created_at_unix": time.time(),
        })
        records.append(rec)
    with (out / "gradient_labels_all.pkl").open("wb") as f:
        pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)
    by_suite = defaultdict(list)
    for r in records:
        by_suite[str(r.get("suite", "unknown"))].append(r)
    for suite, rows in sorted(by_suite.items()):
        with (out / f"gradient_labels_{suite}.pkl").open("wb") as f:
            pickle.dump(rows, f, protocol=pickle.HIGHEST_PROTOCOL)
        (out / f"gradient_labels_{suite}_summary.json").write_text(json.dumps({
            "schema_version": "pi05_v3mix_suite_summary",
            "suite": suite,
            "num_labels": len(rows),
            "num_records": len(rows),
            "samples_per_episode": rows[0].get("samples_per_episode") if rows else None,
            "source_v1": str(args.v1_dir),
            "source_v2": str(args.v2_dir),
            "label_version": "v3mix",
            "created_at_unix": time.time(),
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({
        "schema_version": "pi05_v3mix_manifest",
        "num_labels": len(records),
        "source_v1": str(args.v1_dir),
        "source_v2": str(args.v2_dir),
        "suites": {k: len(v) for k, v in sorted(by_suite.items())},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[V3MIX_DONE] {len(records)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
