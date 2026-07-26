#!/usr/bin/env python3
"""Aggregate corrected per-suite PI0.5 causal MSE files without re-running models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    input_root = Path(args.input_root)
    output_dir = Path(args.output_dir)
    per_sample = []
    for path in sorted(input_root.glob("*/per_sample.jsonl")):
        per_sample.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    if not per_sample:
        raise RuntimeError(f"No completed per-sample files under {input_root}")
    methods = ("ours_v1_gradient", "ours_v3mix", "action_attn", "text_attn", "random")
    rates = sorted({float(item["prune_rate"]) for item in per_sample}, reverse=True)
    summary_rows = []
    for rate in rates:
        ours_values = [item["action_mse"] for item in per_sample if item["prune_rate"] == rate and item["method"] == "ours_v3mix"]
        ours = float(np.mean(ours_values))
        for method in methods:
            values = [item["action_mse"] for item in per_sample if item["prune_rate"] == rate and item["method"] == method]
            summary_rows.append(
                {
                    "scope": "all_suites_40_tasks",
                    "method": method,
                    "prune_rate": rate,
                    "keep_rate": 1.0 - rate,
                    "num_samples": len(values),
                    "action_mse": float(np.mean(values)),
                    "action_mse_std": float(np.std(values)),
                    "mse_ratio_vs_ours_v3mix": float(np.mean(values) / max(ours, 1e-12)),
                }
            )
    payload = {
        "schema_version": "pi05_true_fm_causal_mse_aggregate_v1",
        "num_task_states": len({(item["suite"], item["sample_index"]) for item in per_sample}),
        "rows": summary_rows,
    }
    (output_dir / "summary_all.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "per_sample_all.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in per_sample), encoding="utf-8")
    try:
        import pandas as pd

        pd.DataFrame(summary_rows).to_csv(output_dir / "summary_all.csv", index=False)
        pd.DataFrame(per_sample).to_csv(output_dir / "per_sample_all.csv", index=False)
    except ImportError:
        pass
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
