#!/usr/bin/env python3
"""Train an AGD token ranker from cached features and fused sensitivity labels.

The cache file is expected to contain a dictionary with tensors:

  token_features: [M, N, D]
  positions:      [M, N, 2]
  camera_ids:     [M, N]
  text_features:  [M, D_text]
  state_features: [M, D_state]
  labels:         [M, N]
  valid_mask:     [M, N] optional

This generic trainer is intentionally simple.  Backbone-specific scripts may
materialize this cache from official OpenVLA-OFT, PI0.5, or CogACT pipelines.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .ranker import AGDTokenRanker, RankerConfig, save_ranker_checkpoint
from .sensitivity import pairwise_ranking_loss


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--pairs_per_frame", type=int, default=1024)
    p.add_argument("--margin", type=float, default=0.1)
    p.add_argument("--single_view", action="store_true")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data = torch.load(args.cache, map_location="cpu", weights_only=False)
    valid = data.get("valid_mask", torch.ones_like(data["labels"], dtype=torch.bool))
    state = data.get("state_features", torch.zeros(data["labels"].shape[0], 8))
    cams = data.get("camera_ids", torch.zeros_like(data["labels"], dtype=torch.long))

    ds = TensorDataset(
        data["token_features"].float(),
        data["positions"].float(),
        cams.long(),
        data["text_features"].float(),
        state.float(),
        data["labels"].float(),
        valid.bool(),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    cfg = RankerConfig(
        token_dim=int(data["token_features"].shape[-1]),
        text_dim=int(data["text_features"].shape[-1]),
        state_dim=int(state.shape[-1]),
        hidden_dim=args.hidden_dim,
        num_cameras=1 if args.single_view else int(cams.max().item() + 1),
        use_camera=not args.single_view,
    )
    model = AGDTokenRanker(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        n = 0
        for batch in tqdm(loader, desc=f"epoch {epoch}"):
            token, pos, cam, text, st, label, mask = [x.to(device) for x in batch]
            pred = model(token, pos, cam, text, st)
            loss = pairwise_ranking_loss(pred, label, mask, args.pairs_per_frame, args.margin)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach().cpu())
            n += 1
        mean_loss = total / max(n, 1)
        save_ranker_checkpoint(out_dir / "last.pt", model, {"epoch": epoch, "loss": mean_loss})
        if mean_loss < best_loss:
            best_loss = mean_loss
            save_ranker_checkpoint(out_dir / "best.pt", model, {"epoch": epoch, "loss": mean_loss})
        print(f"epoch={epoch} loss={mean_loss:.6f} best={best_loss:.6f}")


if __name__ == "__main__":
    main()
