#!/usr/bin/env python3
"""Ordered PI0.5 pruning workflow launcher.

The orchestrator records every stage before it starts and refuses to continue
after a failed stage.  This is meant to prevent the half-finished, silent-break
pattern that hurt the previous long pipelines.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="..")
    p.add_argument("--output_root", default="../outputs/pi05_pruning/preonline_20260619")
    p.add_argument("--python", default="python")
    p.add_argument("--start_stage", default="env")
    p.add_argument("--stop_after", default="")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


STAGES = [
    ("env", "scripts-sh/pi05_pruning/check_openpi_env.sh"),
    ("smoke_policy", "scripts-sh/pi05_pruning/smoke_policy_import.sh"),
    ("label_v1", "scripts-sh/pi05_pruning/run_labelgen_v1.sh"),
    ("label_v2", "scripts-sh/pi05_pruning/run_labelgen_v2.sh"),
    ("label_v3mix", "scripts-sh/pi05_pruning/build_v3mix_labels.sh"),
    ("feature_cache", "scripts-sh/pi05_pruning/build_feature_cache.sh"),
    ("offline_mse", "scripts-sh/pi05_pruning/run_offline_mse_512.sh"),
    ("gate_sweep", "scripts-sh/pi05_pruning/train_gate_sweep.sh"),
    ("risk_rows", "scripts-sh/pi05_pruning/build_risk_rows.sh"),
    ("risk_sweep", "scripts-sh/pi05_pruning/train_riskhead_sweep.sh"),
    ("select", "scripts-sh/pi05_pruning/select_best_weights.sh"),
]


def write_event(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    root = Path(args.root)
    out = Path(args.output_root)
    events = out / "workflow_events.jsonl"
    stage_names = [s for s, _ in STAGES]
    if args.start_stage not in stage_names:
        raise SystemExit(f"unknown start stage {args.start_stage}; choices={stage_names}")
    start_idx = stage_names.index(args.start_stage)
    env = os.environ.copy()
    env.update({"ROOT": str(root), "OUTPUT_ROOT": str(out), "PYTHON": args.python})
    for name, script in STAGES[start_idx:]:
        script_path = root / script
        write_event(events, {"time": time.time(), "stage": name, "event": "start", "script": str(script_path)})
        if args.dry_run:
            rc = 0
        else:
            log = out / "logs" / f"{name}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("w", encoding="utf-8") as f:
                proc = subprocess.run(["bash", str(script_path)], cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT)
            rc = proc.returncode
        write_event(events, {"time": time.time(), "stage": name, "event": "end", "returncode": rc})
        if rc != 0:
            raise SystemExit(f"stage failed: {name}; see {out / 'logs' / (name + '.log')}")
        if args.stop_after and name == args.stop_after:
            break
    (out / "DONE_PREONLINE.txt").write_text(f"completed_through={name}\n", encoding="utf-8")


if __name__ == "__main__":
    main()

