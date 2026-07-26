#!/usr/bin/env python3
"""Warm-up smoke for the compiled PI0.5 pre-LLM pruning path."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes

from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs
from code_for_analysis.pi05_pruning.policy import create_pi05_pruning_policy
from code_for_analysis.pi05_pruning.schema import Method


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", default="vla_iap", choices=[m.value for m in Method])
    parser.add_argument("--prune-rate", type=float, default=0.9)
    parser.add_argument("--base-budget-policy", default="global_topk")
    parser.add_argument("--wrist-budget-weight", type=float, default=1.0)
    parser.add_argument("--view-min-budget-share", type=float, default=0.0)
    parser.add_argument("--view-max-budget-share", type=float, default=1.0)
    args = parser.parse_args()
    _, _, dataset = iter_rlds_episodes("data/modified_libero_rlds", args.suite)
    episode = next(iter(dataset))
    payload = next(extract_step_payload(step) for step in list(episode["steps"]) if extract_step_payload(step) is not None)
    policy = create_pi05_pruning_policy(
        checkpoint="gs://openpi-assets/checkpoints/pi05_libero",
        method=Method(args.method),
        prune_rate=args.prune_rate,
        selector_device="cpu",
        num_steps=10,
        semantic_anchor_ratio=0.0,
        lambda_redundancy=0.0,
        view_min_budget_share=args.view_min_budget_share,
        view_max_budget_share=args.view_max_budget_share,
        extra={
            "base_budget_policy": args.base_budget_policy,
            "wrist_budget_weight": args.wrist_budget_weight,
            "min_view_share": args.view_min_budget_share,
            "max_view_share": args.view_max_budget_share,
        },
    )
    obs = raw_to_policy_obs(payload)
    timings = []
    for _ in range(2):
        start = time.monotonic()
        out = policy.infer(obs)
        timings.append({"wall_ms": (time.monotonic() - start) * 1000.0, "policy_ms": out["policy_timing"]["infer_ms"]})
    pruning_info = out["pruning_info"]
    result = {
        "status": "passed",
        "suite": args.suite,
        "method": args.method,
        "prune_rate": args.prune_rate,
        "clean_budget": {
            "base_budget_policy": args.base_budget_policy,
            "wrist_budget_weight": args.wrist_budget_weight,
            "view_min_budget_share": args.view_min_budget_share,
            "view_max_budget_share": args.view_max_budget_share,
        },
        "timings": timings,
        "action_shape": list(out["actions"].shape),
        "num_visual_tokens": int(pruning_info["num_visual_tokens"]),
        "num_visual_kept": int(pruning_info["num_visual_kept"]),
        "valid_visual_tokens": int(pruning_info.get("valid_visual_tokens", -1)),
        "invalid_visual_tokens_removed": int(pruning_info.get("invalid_visual_tokens_removed", -1)),
        "prefix_len_before": int(pruning_info.get("prefix_len_before", -1)),
        "prefix_len_after": int(pruning_info.get("prefix_len_after", -1)),
        "kv_cache_prefix_len": int(pruning_info.get("kv_cache_prefix_len", -1)),
        "physical_visual_deletion": bool(pruning_info.get("physical_visual_deletion", False)),
        "execution": pruning_info.get("execution"),
        "fixed_visual_keep_ratio": float(pruning_info.get("fixed_visual_keep_ratio", -1.0)),
        "per_view_kept": pruning_info.get("per_view_kept", {}),
        "selector_overhead_ms": float(pruning_info.get("selector_overhead_ms", -1.0)),
        "selector": pruning_info["selector"],
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
