#!/usr/bin/env python3
"""Merge an interrupted LIBERO-Plus evaluation with its resumed suffix."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--original", required=True)
    p.add_argument("--resumed", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--expected-tasks", type=int, required=True)
    args = p.parse_args()

    rows_by_task = {}
    for row in read_rows(Path(args.original)) + read_rows(Path(args.resumed)):
        rows_by_task[int(row["task_id"])] = row
    rows = [rows_by_task[k] for k in sorted(rows_by_task)]
    if len(rows) != args.expected_tasks or [int(r["task_id"]) for r in rows] != list(range(args.expected_tasks)):
        raise RuntimeError(f"incomplete merged resume: got {len(rows)}/{args.expected_tasks} contiguous tasks")

    categories = defaultdict(lambda: {"total_count": 0, "success_count": 0})
    timing_rows = []
    for row in rows:
        category = row.get("task_category", "")
        categories[category]["total_count"] += 1
        categories[category]["success_count"] += int(bool(row.get("success", False)))
        if row.get("chunk_timing_mean"):
            timing_rows.append(row["chunk_timing_mean"])
    timing = {}
    if timing_rows:
        for key in sorted(set().union(*(x.keys() for x in timing_rows))):
            vals = [float(x[key]) for x in timing_rows if key in x]
            timing[key] = float(np.mean(vals))

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "episodes_merged.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    summary = {
        "schema_version": "libero_plus_resumed_merged_v1",
        "total_episodes": len(rows),
        "total_successes": sum(bool(r.get("success", False)) for r in rows),
        "success_rate": float(np.mean([bool(r.get("success", False)) for r in rows])),
        "chunk_timing_mean": timing,
        "category_stats": dict(sorted(categories.items())),
        "original_episodes": args.original,
        "resumed_episodes": args.resumed,
    }
    (out / "summary_merged.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("[LIBERO_PLUS_RESUME_MERGED] " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
