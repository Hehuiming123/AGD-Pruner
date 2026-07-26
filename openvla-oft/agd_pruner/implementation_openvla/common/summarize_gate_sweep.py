#!/usr/bin/env python3
"""Summarize cached Gate sweep checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gate_dir", required=True)
    p.add_argument("--output", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    gate_dir = Path(args.gate_dir)
    rows = []
    for run in sorted(gate_dir.iterdir()):
        hist_path = run / "history.json"
        args_path = run / "args.json"
        if not hist_path.exists():
            continue
        hist = json.loads(hist_path.read_text(encoding="utf-8")).get("history", [])
        if not hist:
            continue
        cfg = json.loads(args_path.read_text(encoding="utf-8")) if args_path.exists() else {}
        best = max(hist, key=lambda x: x.get("overlap_mean", -1))
        rows.append(
            {
                "run_name": run.name,
                "best_epoch": best.get("epoch"),
                "overlap_mean": best.get("overlap_mean"),
                "overlap_keep_0.9": best.get("overlap_keep_0.9"),
                "overlap_keep_0.7": best.get("overlap_keep_0.7"),
                "overlap_keep_0.5": best.get("overlap_keep_0.5"),
                "overlap_keep_0.3": best.get("overlap_keep_0.3"),
                "val_loss": best.get("val_loss"),
                "train_loss": best.get("train_loss"),
                "lr": cfg.get("lr"),
                "dist_weight": cfg.get("dist_weight"),
                "rank_strategy": cfg.get("rank_strategy"),
                "keep_ratios": cfg.get("keep_ratios"),
                "keep_weights": cfg.get("keep_weights"),
                "hidden_dim": cfg.get("hidden_dim"),
                "dropout": cfg.get("dropout"),
                "checkpoint": str(run / "best.pt"),
            }
        )
    rows.sort(key=lambda x: (x["overlap_mean"] is not None, x["overlap_mean"]), reverse=True)
    out = Path(args.output) if args.output else gate_dir / "sweep_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["run_name"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")
    for row in rows[:8]:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
