#!/usr/bin/env python3
"""CLI wrapper for the official-style PI0.5 FastV LIBERO rollout.

This file intentionally does not implement FastV.  It only exposes the
existing `openpi.baselines.fastv.libero_rollout` runner with convenient
arguments for our experiment scripts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from openpi.baselines.fastv.libero_rollout import FastVLiberoRolloutArgs
from openpi.baselines.fastv.libero_rollout import run_fastv_libero_rollout


def _ints_csv(value: str) -> tuple[int, ...]:
    if not value:
        return ()
    return tuple(int(part) for part in value.split(",") if part.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official-style PI0.5 FastV LIBERO rollout.")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--task-suite-name", default="libero_spatial")
    parser.add_argument("--task-ids", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--init-state-indices", default="0,1")
    parser.add_argument("--pytorch-device", default=None)
    parser.add_argument("--config", default="pi05_libero")
    parser.add_argument("--libero-root", default="pi/third_party/libero")
    parser.add_argument("--fastv-k", type=int, default=2)
    parser.add_argument("--fastv-r", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--action-seed", type=int, default=0)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--max-env-steps", type=int, default=400)
    parser.add_argument("--timing-warmup-repeats", type=int, default=0)
    parser.add_argument("--timing-repeats", type=int, default=1)
    parser.add_argument("--fast-rollout-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-on-exception", action="store_true")
    args = parser.parse_args()

    rollout_args = FastVLiberoRolloutArgs(
        config=args.config,
        checkpoint_dir=Path(args.checkpoint_dir),
        output_dir=Path(args.output_dir),
        overwrite=bool(args.overwrite),
        pytorch_device=args.pytorch_device,
        libero_root=Path(args.libero_root),
        task_suite_name=args.task_suite_name,
        task_ids=_ints_csv(args.task_ids),
        init_state_indices=_ints_csv(args.init_state_indices),
        resume=bool(args.resume),
        seed=int(args.seed),
        action_seed=int(args.action_seed),
        num_steps=int(args.num_steps),
        max_env_steps=int(args.max_env_steps),
        fastv_k=int(args.fastv_k),
        fastv_r=float(args.fastv_r),
        timing_warmup_repeats=int(args.timing_warmup_repeats),
        timing_repeats=int(args.timing_repeats),
        fast_rollout_only=bool(args.fast_rollout_only),
        fail_on_exception=bool(args.fail_on_exception),
    )
    summary = run_fastv_libero_rollout(rollout_args)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
