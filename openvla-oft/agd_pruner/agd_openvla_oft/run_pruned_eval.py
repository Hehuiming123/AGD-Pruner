#!/usr/bin/env python3
"""OpenVLA-OFT pruned evaluation entry point.

This file intentionally keeps the official evaluator call as a local hook.  The
selection logic is fully implemented in `agd_core.selection`.
"""

from __future__ import annotations

import argparse

from agd_core.selection import SelectionConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/openvla_oft")
    parser.add_argument("--ranker", default="weights/openvla_oft_ranker_10k.pt")
    parser.add_argument("--prune_rate", type=float, default=0.70)
    parser.add_argument("--lambda_sp", type=float, default=0.1)
    parser.add_argument("--q_min", type=float, default=0.35)
    parser.add_argument("--q_max", type=float, default=0.65)
    args = parser.parse_args()
    cfg = SelectionConfig(args.prune_rate, args.lambda_sp, args.q_min, args.q_max, single_view=False)
    print(f"Run the official OpenVLA-OFT LIBERO evaluator with ranker={args.ranker} and selector={cfg}")


if __name__ == "__main__":
    main()
