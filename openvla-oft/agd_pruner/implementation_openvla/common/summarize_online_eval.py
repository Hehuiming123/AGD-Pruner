#!/usr/bin/env python3
"""Summarize OpenVLA-OFT causal-pruning LIBERO online eval directories."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_root", required=True)
    p.add_argument("--output_csv", default=None)
    p.add_argument("--baseline_run", default=None, help="Optional run name used to compute relative success percentage.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.eval_root)
    rows = []
    baseline_rate = None
    for summary_path in sorted(root.glob("*/summary.json")):
        obj = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary_path.parent.name
        rate = float(obj.get("success_rate", 0.0))
        if args.baseline_run and run == args.baseline_run:
            baseline_rate = rate
        timing = obj.get("chunk_timing_mean", {})
        rows.append(
            {
                "run_name": run,
                "suite": obj.get("args", {}).get("task_suite_name"),
                "episodes": obj.get("total_episodes"),
                "successes": obj.get("total_successes"),
                "success_rate": rate,
                "score_ms": timing.get("score_ms"),
                "pruned_ms": timing.get("pruned_ms"),
                "total_server_ms": timing.get("total_server_ms"),
                "client_roundtrip_ms": timing.get("client_roundtrip_ms"),
                "kept_tokens": timing.get("kept_tokens"),
                "num_vis_tokens": timing.get("num_vis_tokens"),
                "summary": str(summary_path),
            }
        )
    for row in rows:
        row["baseline_percent"] = None if not baseline_rate else 100.0 * float(row["success_rate"]) / baseline_rate
    out = Path(args.output_csv) if args.output_csv else root / "online_eval_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else ["run_name"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
