#!/usr/bin/env python3
"""WebSocket server for PI0.5 pruning policies."""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPENPI_ROOT = ROOT / "openpi"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OPENPI_ROOT / "src"))

from openpi.serving import websocket_policy_server

from code_for_analysis.pi05_pruning.policy import create_pi05_pruning_policy
from code_for_analysis.pi05_pruning.schema import Method


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--method", required=True, choices=[m.value for m in Method])
    p.add_argument("--prune_rate", type=float, default=0.0)
    p.add_argument("--gate_checkpoint", default="")
    p.add_argument("--risk_checkpoint", default="")
    p.add_argument("--selector_device", default="cuda")
    p.add_argument("--num_steps", type=int, default=10)
    p.add_argument("--port", type=int, default=18082)
    p.add_argument("--default_prompt", default=None)
    p.add_argument("--model_config", default="pi05_libero", choices=["pi0_libero", "pi05_libero"])
    p.add_argument("--fastv_k", type=int, default=3)
    p.add_argument("--vla_pruner_layer", type=int, default=9)
    p.add_argument("--budget_mode", choices=["auto", "coarse", "normal", "fine"], default="auto")
    p.add_argument("--wrist_budget_weight", type=float, default=1.35)
    p.add_argument(
        "--base_budget_policy",
        choices=["per_view_adaptive", "view_adaptive", "global_topk"],
        default="per_view_adaptive",
    )
    p.add_argument("--view_min_budget_share", type=float, default=0.40)
    p.add_argument("--view_max_budget_share", type=float, default=0.60)
    p.add_argument("--semantic_anchor_ratio", type=float, default=0.05)
    p.add_argument("--lambda_redundancy", type=float, default=0.04)
    return p.parse_args()


def main():
    args = parse_args()
    extra = {
        "fastv_k": args.fastv_k,
        "vla_pruner_layer": args.vla_pruner_layer,
        "budget_mode": args.budget_mode,
        "wrist_budget_weight": args.wrist_budget_weight,
        "base_budget_policy": args.base_budget_policy,
    }
    policy = create_pi05_pruning_policy(
        checkpoint=args.checkpoint,
        method=Method(args.method),
        prune_rate=args.prune_rate if args.method != "full" else 0.0,
        gate_checkpoint=args.gate_checkpoint or None,
        risk_checkpoint=args.risk_checkpoint or None,
        selector_device=args.selector_device,
        num_steps=args.num_steps,
        default_prompt=args.default_prompt,
        extra=extra,
        model_config_name=args.model_config,
        view_min_budget_share=args.view_min_budget_share,
        view_max_budget_share=args.view_max_budget_share,
        semantic_anchor_ratio=args.semantic_anchor_ratio,
        lambda_redundancy=args.lambda_redundancy,
    )
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating PI0.5 pruning server on %s (%s), port=%s", hostname, local_ip, args.port)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy.metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
