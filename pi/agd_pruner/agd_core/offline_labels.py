#!/usr/bin/env python3
"""Generic offline construction of fused sensitivity labels.

Backbone-specific adapters are loaded by import path.  An adapter must expose:

  iter_samples(num_frames)
  forward_with_tokens(sample)
  action_loss_self(output)
  action_loss_residual(output, sample)
  materialize_record(sample, output, self_scores, residual_scores, fused_scores)

This keeps AGD label construction independent from backbone-specific code.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import torch
from tqdm import tqdm

from .sensitivity import fused_sensitivity, gradient_norm_scores


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True, help="Import path, e.g. agd_openvla_oft.adapter:OpenVLAOFTAdapter")
    p.add_argument("--checkpoint", default="checkpoints/base_policy")
    p.add_argument("--data", default="data/demonstrations")
    p.add_argument("--output", required=True)
    p.add_argument("--num_frames", type=int, default=10000)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_adapter(spec: str, **kwargs):
    module_name, cls_name = spec.split(":")
    module = importlib.import_module(module_name)
    cls = getattr(module, cls_name)
    return cls(**kwargs)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    adapter = load_adapter(args.adapter, checkpoint=args.checkpoint, data_root=args.data, device=device)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for sample in tqdm(adapter.iter_samples(args.num_frames), total=args.num_frames, desc="AGD labels"):
        output = adapter.forward_with_tokens(sample)
        token_tensor = output["visual_tokens"]
        valid_mask = output.get("valid_mask")

        self_loss = adapter.action_loss_self(output)
        self_scores = gradient_norm_scores(self_loss, token_tensor)

        residual_loss = adapter.action_loss_residual(output, sample)
        residual_scores = gradient_norm_scores(residual_loss, token_tensor)

        fused = fused_sensitivity(self_scores, residual_scores, alpha=args.alpha, valid_mask=valid_mask)
        records.append(adapter.materialize_record(sample, output, self_scores, residual_scores, fused))

    torch.save({"records": records, "alpha": args.alpha, "num_frames": len(records)}, out_dir / "labels.pt")
    print(f"saved {len(records)} records to {out_dir / 'labels.pt'}")


if __name__ == "__main__":
    main()
