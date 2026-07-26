#!/usr/bin/env python3
"""Select an OpenVLA-OFT Gate checkpoint from overlap and offline MSE summaries."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sweep_csv", required=True)
    p.add_argument("--offline_root", required=True)
    p.add_argument("--output_json", required=True)
    p.add_argument("--output_txt", required=True)
    return p.parse_args()


def read_csv(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def as_float(x, default=None):
    try:
        if x in (None, ""):
            return default
        y = float(x)
        if math.isnan(y):
            return default
        return y
    except Exception:
        return default


def offline_mse(offline_root: Path, run_name: str):
    path = offline_root / run_name / "oracle_summary.json"
    if not path.exists():
        path = offline_root / run_name / "summary.json"
    if not path.exists():
        return None, {}
    obj = json.loads(path.read_text(encoding="utf-8"))
    vals = {}
    for keep in [0.9, 0.7, 0.5, 0.3, 0.1]:
        mses = []
        for key, row in obj.get("summary", {}).items():
            if f"/gate/keep_{keep:.2f}" in key:
                mses.append(float(row["mse"]))
        vals[f"offline_gate_mse_keep_{keep:.1f}"] = sum(mses) / len(mses) if mses else None
    present = [v for v in vals.values() if v is not None]
    return (sum(present) / len(present) if present else None), vals


def main():
    args = parse_args()
    rows = read_csv(Path(args.sweep_csv))
    enriched = []
    for row in rows:
        mean_mse, mse_by_keep = offline_mse(Path(args.offline_root), row["run_name"])
        row = dict(row)
        row["offline_gate_mse_mean"] = mean_mse
        row.update(mse_by_keep)
        enriched.append(row)

    with_mse = [r for r in enriched if r.get("offline_gate_mse_mean") is not None]
    if with_mse:
        selected = sorted(
            with_mse,
            key=lambda r: (
                as_float(r["offline_gate_mse_mean"], float("inf")),
                -as_float(r.get("overlap_mean"), -1.0),
                as_float(r.get("val_loss"), float("inf")),
            ),
        )[0]
    else:
        selected = sorted(
            enriched,
            key=lambda r: (
                -as_float(r.get("overlap_mean"), -1.0),
                as_float(r.get("val_loss"), float("inf")),
            ),
        )[0]

    out = {"selected": selected, "rows": enriched}
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.output_txt).write_text(str(selected["checkpoint"]) + "\n", encoding="utf-8")
    print(json.dumps({"selected": selected}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
