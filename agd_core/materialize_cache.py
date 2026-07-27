#!/usr/bin/env python3
"""Convert fused sensitivity-label records into a ranker-training cache."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--labels", required=True)
    p.add_argument("--output", required=True)
    return p.parse_args()


def stack_field(records, key):
    vals = [r[key] for r in records]
    if isinstance(vals[0], torch.Tensor):
        return torch.stack([v.cpu() for v in vals])
    return torch.as_tensor(vals)


def main() -> None:
    args = parse_args()
    obj = torch.load(args.labels, map_location="cpu", weights_only=False)
    records = obj["records"]
    cache = {
        "token_features": stack_field(records, "token_features").float(),
        "positions": stack_field(records, "positions").float(),
        "camera_ids": stack_field(records, "camera_ids").long(),
        "text_features": stack_field(records, "text_features").float(),
        "state_features": stack_field(records, "state_features").float(),
        "labels": stack_field(records, "fused_scores").float(),
    }
    if "valid_mask" in records[0]:
        cache["valid_mask"] = stack_field(records, "valid_mask").bool()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, out)
    print(f"saved cache to {out}")


if __name__ == "__main__":
    main()
