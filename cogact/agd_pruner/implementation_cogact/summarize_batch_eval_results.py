#!/usr/bin/env python3
"""Summarize CogACT SIMPLER batch-eval JSON outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_root", required=True, help="Directory containing per-task batch_eval_results_*.json files.")
    parser.add_argument("--output", required=True, help="Summary JSON path.")
    return parser.parse_args()


def task_name(config_name: str) -> str:
    return config_name.split("/", 1)[0]


def main() -> None:
    args = parse_args()
    result_root = Path(args.result_root)
    out_json = Path(args.output)
    files = sorted(result_root.glob("*/batch_eval_results_*.json")) + sorted(result_root.glob("batch_eval_results_*.json"))

    by_task: dict[str, dict] = {}
    total_elapsed = 0.0
    config_summary: dict[str, dict] = {}
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        total_elapsed += float(data.get("total_elapsed_s", 0.0))
        for task, item in data.get("config_summary", {}).items():
            entry = config_summary.setdefault(task, {"configs": 0, "trials": 0})
            entry["configs"] += int(item.get("configs", 0))
            entry["trials"] += int(item.get("trials", 0))
        for name, result in data.get("results", {}).items():
            task = task_name(name)
            n = int(result.get("n_episodes", 0))
            succ = float(result.get("avg_success", 0.0)) * n
            elapsed = float(result.get("elapsed_s", 0.0))
            entry = by_task.setdefault(task, {"configs": 0, "trials": 0, "success_sum": 0.0, "elapsed_s": 0.0})
            entry["configs"] += 1
            entry["trials"] += n
            entry["success_sum"] += succ
            entry["elapsed_s"] += elapsed

    rows = []
    total_trials = 0
    total_success_sum = 0.0
    for task in ["pick", "move", "drawer", "apple"]:
        if task not in by_task:
            continue
        entry = by_task[task]
        trials = int(entry["trials"])
        success_rate = float(entry["success_sum"]) / max(1, trials)
        total_trials += trials
        total_success_sum += float(entry["success_sum"])
        rows.append(
            {
                "task": task,
                "configs": int(entry["configs"]),
                "trials": trials,
                "success_rate": success_rate,
                "elapsed_s": float(entry["elapsed_s"]),
            }
        )

    summary = {
        "result_root": str(result_root),
        "num_files": len(files),
        "files": [str(path) for path in files],
        "config_summary": config_summary,
        "tasks": rows,
        "overall": {
            "trials": total_trials,
            "success_rate": total_success_sum / max(1, total_trials),
            "elapsed_s_sum": total_elapsed,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    out_csv = out_json.with_suffix(".csv")
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["task", "configs", "trials", "success_rate", "elapsed_s"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved summary -> {out_json}")
    print(f"Saved table   -> {out_csv}")
    for row in rows:
        print(
            f"{row['task']:>6}: {row['success_rate'] * 100:6.2f}% "
            f"over {row['configs']} configs / {row['trials']} trials"
        )
    print(f"overall: {summary['overall']['success_rate'] * 100:.2f}% over {total_trials} trials")


if __name__ == "__main__":
    main()
