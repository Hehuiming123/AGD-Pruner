#!/usr/bin/env python3
from __future__ import annotations

import argparse

from agd_core.selection import SelectionConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/cogact")
    parser.add_argument("--ranker", default="weights/cogact_ranker_10k.pt")
    parser.add_argument("--prune_rate", type=float, default=0.70)
    parser.add_argument("--lambda_sp", type=float, default=0.1)
    args = parser.parse_args()
    cfg = SelectionConfig(args.prune_rate, args.lambda_sp, single_view=True)
    print(f"Run the CogACT SIMPLER evaluator with ranker={args.ranker} and selector={cfg}")


if __name__ == "__main__":
    main()
