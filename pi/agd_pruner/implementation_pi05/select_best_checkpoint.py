#!/usr/bin/env python3
"""Select the lowest validation-loss checkpoint from a Gate or RiskHead sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep_dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    candidates = []
    for history in Path(args.sweep_dir).glob("*/history.json"):
        data = json.loads(history.read_text(encoding="utf-8"))
        rows = data.get("history", data.get("metrics", data)) if isinstance(data, dict) else data
        # Canonical OpenVLA-OFT Gate selection is based on mean Top-K overlap,
        # with validation loss used only for RiskHead rows that lack overlap.
        if rows and "overlap_mean" in rows[0]:
            best = max(rows, key=lambda row: float(row["overlap_mean"]))
            score_key, score_value = "overlap_mean", float(best["overlap_mean"])
        else:
            best = min(rows, key=lambda row: float(row["val_loss"]))
            score_key, score_value = "val_loss", float(best["val_loss"])
        candidates.append({"run": history.parent.name, "checkpoint": str(history.parent / "best.pt"), "val_loss": float(best["val_loss"]), score_key: score_value, "epoch": int(best["epoch"])})
    if not candidates:
        raise RuntimeError("No completed histories found")
    selected = max(candidates, key=lambda row: row["overlap_mean"]) if "overlap_mean" in candidates[0] else min(candidates, key=lambda row: row["val_loss"])
    Path(args.output).write_text(json.dumps({"selected": selected, "candidates": candidates}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(selected), flush=True)


if __name__ == "__main__":
    main()
