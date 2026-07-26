#!/usr/bin/env python3
"""Summarize fixed-budget complementary-selector oracle MSE runs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


METHOD_NAMES = {
    "gate": "V1-new Gate",
    "gate_mmr": "Causal+MMR",
    "gate_density": "Causal+DensityPenalty",
    "gate_spatial_nms": "Causal+SpatialPenalty",
    "gate_view": "Causal+ViewBudget",
    "gate_view_floor": "Causal+ViewFloor",
    "gate_mmr_view": "Causal+MMR+View",
    "gate_mmr_view_floor": "Causal+MMR+ViewFloor",
    "gate_mmr_view_mem": "Causal+MMR+View+Memory",
    "gate_density_view_floor": "Causal+Density+ViewFloor",
    "gate_spatial_view_floor": "Causal+Spatial+ViewFloor",
    "gate_semantic": "Causal+SemanticAnchor",
    "gate_semantic_iou": "Causal+SemanticIoUProtect",
    "gate_guarded": "V1.5 GuardedCausal",
    "gate_motion": "Causal+MotionAnchor",
    "gate_geometry": "Causal+GeometryAnchor",
    "gate_sem_mot_geo": "Causal+Semantic+Motion+Geometry",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--output_csv", required=True)
    p.add_argument("--output_md", required=True)
    return p.parse_args()


def load_rows(root: Path):
    rows = []
    for path in sorted(root.glob("*/oracle_details.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rows.append(json.loads(line))
    return rows


def mean(vals, default=0.0):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else float(default)


def aggregate(rows, group_keys):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in group_keys)].append(r)
    out = []
    for key, vals in sorted(grouped.items()):
        rec = dict(zip(group_keys, key))
        method = rec.get("method")
        keep = float(rec.get("requested_keep_ratio", vals[0].get("requested_keep_ratio", 1.0)))
        rec.update(
            {
                "method_name": METHOD_NAMES.get(method, method),
                "prune_rate": 1.0 - keep,
                "n": len(vals),
                "mse": mean([v.get("mse") for v in vals]),
                "selection_ms": 1000.0 * mean([v.get("selection_s") for v in vals]),
                "forward_ms": 1000.0 * mean([v.get("pruned_forward_s") for v in vals]),
                "kept_tokens": mean([v.get("kept_tokens") for v in vals]),
                "keep_ratio_actual": mean([v.get("keep_ratio_actual") for v in vals]),
                "mean_selected_similarity": mean([v.get("mean_selected_similarity") for v in vals]),
                "view0_tokens": mean([v.get("view_counts", {}).get("0") for v in vals]),
                "view1_tokens": mean([v.get("view_counts", {}).get("1") for v in vals]),
                "view0_ratio": mean([v.get("view_ratios", {}).get("0") for v in vals]),
                "view1_ratio": mean([v.get("view_ratios", {}).get("1") for v in vals]),
                "temporal_iou": mean([v.get("temporal_iou") for v in vals], default=-1.0),
                "semantic_anchors": mean([v.get("anchor_counts", {}).get("semantic") for v in vals]),
                "motion_anchors": mean([v.get("anchor_counts", {}).get("motion") for v in vals]),
                "geometric_anchors": mean([v.get("anchor_counts", {}).get("geometric") for v in vals]),
            }
        )
        out.append(rec)
    return out


def add_relative_metrics(overall):
    gate_by_keep = {
        float(r["requested_keep_ratio"]): r
        for r in overall
        if r.get("method") == "gate"
    }
    for r in overall:
        gate = gate_by_keep.get(float(r["requested_keep_ratio"]))
        if gate:
            r["mse_vs_gate"] = r["mse"] / max(gate["mse"], 1e-12)
            r["selection_ms_vs_gate"] = r["selection_ms"] / max(gate["selection_ms"], 1e-12)
            r["similarity_vs_gate"] = r["mean_selected_similarity"] / max(gate["mean_selected_similarity"], 1e-12)
        else:
            r["mse_vs_gate"] = 0.0
            r["selection_ms_vs_gate"] = 0.0
            r["similarity_vs_gate"] = 0.0


def write_csv(path: Path, rows):
    fieldnames = [
        "suite",
        "method",
        "method_name",
        "requested_keep_ratio",
        "prune_rate",
        "n",
        "mse",
        "mse_vs_gate",
        "selection_ms",
        "selection_ms_vs_gate",
        "forward_ms",
        "kept_tokens",
        "keep_ratio_actual",
        "mean_selected_similarity",
        "similarity_vs_gate",
        "view0_tokens",
        "view1_tokens",
        "view0_ratio",
        "view1_ratio",
        "temporal_iou",
        "semantic_anchors",
        "motion_anchors",
        "geometric_anchors",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def write_md(path: Path, overall, per_suite):
    lines = []
    lines.append("# Causal Complementary Oracle MSE Summary")
    lines.append("")
    lines.append("Lower MSE is better. `MSE/Gate < 1` means the selector is closer to full-model actions than V1-new Gate under the same token budget.")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append("| Method | Prune | Keep | MSE | MSE/Gate | Selection ms | Kept | CosSim | View0/View1 | Sem/Mot/Geo |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in overall:
        lines.append(
            f"| {r['method_name']} | {100*r['prune_rate']:.0f}% | {100*float(r['requested_keep_ratio']):.0f}% | "
            f"{r['mse']:.6f} | {r['mse_vs_gate']:.3f} | {r['selection_ms']:.3f} | "
            f"{r['kept_tokens']:.1f} | {r['mean_selected_similarity']:.4f} | "
            f"{r['view0_tokens']:.1f}/{r['view1_tokens']:.1f} | "
            f"{r.get('semantic_anchors', 0.0):.1f}/{r.get('motion_anchors', 0.0):.1f}/{r.get('geometric_anchors', 0.0):.1f} |"
        )
    lines.append("")
    lines.append("## Per Suite")
    lines.append("")
    lines.append("| Suite | Method | Prune | MSE | MSE/Gate | Selection ms | Kept | CosSim | View0/View1 | Sem/Mot/Geo |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in per_suite:
        lines.append(
            f"| {r['suite']} | {r['method_name']} | {100*r['prune_rate']:.0f}% | "
            f"{r['mse']:.6f} | {r.get('mse_vs_gate', 0.0):.3f} | {r['selection_ms']:.3f} | "
            f"{r['kept_tokens']:.1f} | {r['mean_selected_similarity']:.4f} | "
            f"{r['view0_tokens']:.1f}/{r['view1_tokens']:.1f} | "
            f"{r.get('semantic_anchors', 0.0):.1f}/{r.get('motion_anchors', 0.0):.1f}/{r.get('geometric_anchors', 0.0):.1f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    root = Path(args.root)
    rows = load_rows(root)
    if not rows:
        raise SystemExit(f"No oracle_details.jsonl rows found under {root}")
    overall = aggregate(rows, ["method", "requested_keep_ratio"])
    for r in overall:
        r["suite"] = "overall"
    add_relative_metrics(overall)

    per_suite = aggregate(rows, ["suite", "method", "requested_keep_ratio"])
    # Relative MSE per suite/keep against that suite's Gate baseline.
    gate = {
        (r["suite"], float(r["requested_keep_ratio"])): r
        for r in per_suite
        if r["method"] == "gate"
    }
    for r in per_suite:
        g = gate.get((r["suite"], float(r["requested_keep_ratio"])))
        r["mse_vs_gate"] = r["mse"] / max(g["mse"], 1e-12) if g else 0.0
        r["selection_ms_vs_gate"] = r["selection_ms"] / max(g["selection_ms"], 1e-12) if g else 0.0
        r["similarity_vs_gate"] = r["mean_selected_similarity"] / max(g["mean_selected_similarity"], 1e-12) if g else 0.0

    all_rows = overall + per_suite
    write_csv(Path(args.output_csv), all_rows)
    write_md(Path(args.output_md), overall, per_suite)
    print(f"rows={len(rows)}")
    print(f"csv={args.output_csv}")
    print(f"md={args.output_md}")


if __name__ == "__main__":
    main()
