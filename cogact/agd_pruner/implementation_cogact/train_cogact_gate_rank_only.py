#!/usr/bin/env python3
"""Train a lightweight CogACT visual-token Gate with rank-only supervision.

The label shards are produced by generate_cogact_fractal_uniform_labels.py and
contain projected visual token features plus V1/V2/V3Mix token scores.  This
trainer intentionally optimizes only pairwise ranking loss so it matches the
current paper setting: the Gate learns the action-gradient token ordering, not a
calibrated score regression target.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def find_shards(label_dir: Path) -> list[Path]:
    shards = sorted(label_dir.glob("labels_shard_*.pkl"))
    if not shards:
        shards = sorted(label_dir.glob("worker_*/labels_shard_*.pkl"))
    if not shards:
        raise FileNotFoundError(f"No labels_shard_*.pkl found under {label_dir}")
    return shards


class CogACTGate(nn.Module):
    def __init__(self, input_dim: int = 4096, hidden_dim: int = 512, dropout: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def load_records(path: Path) -> list[dict]:
    with path.open("rb") as f:
        data = pickle.load(f)
    if not isinstance(data, list):
        raise TypeError(f"{path} is {type(data)}, expected list")
    return data


def iter_records(
    shards: list[Path],
    *,
    seed: int,
    max_samples: int,
    shuffle: bool,
) -> Iterable[dict]:
    rng = random.Random(seed)
    paths = list(shards)
    if shuffle:
        rng.shuffle(paths)
    yielded = 0
    for path in paths:
        records = load_records(path)
        if shuffle:
            rng.shuffle(records)
        for rec in records:
            yield rec
            yielded += 1
            if max_samples > 0 and yielded >= max_samples:
                return


def to_batch(records: list[dict], target_key: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    feats = []
    scores = []
    for rec in records:
        feat = np.asarray(rec["visual_features"])
        if feat.ndim == 3 and feat.shape[0] == 1:
            feat = feat[0]
        score = np.asarray(rec[target_key], dtype=np.float32)
        feats.append(feat.astype(np.float16, copy=False))
        scores.append(score)
    x = torch.as_tensor(np.stack(feats, axis=0), device=device, dtype=torch.float32)
    y = torch.as_tensor(np.stack(scores, axis=0), device=device, dtype=torch.float32)
    return x, y


def pairwise_rank_loss(
    pred: torch.Tensor,
    teacher: torch.Tensor,
    *,
    pairs_per_sample: int,
    temperature: float,
    min_gap: float,
) -> tuple[torch.Tensor, float]:
    bsz, ntok = teacher.shape
    idx_a = torch.randint(0, ntok, (bsz, pairs_per_sample), device=teacher.device)
    idx_b = torch.randint(0, ntok, (bsz, pairs_per_sample), device=teacher.device)
    ta = teacher.gather(1, idx_a)
    tb = teacher.gather(1, idx_b)
    gap = ta - tb
    valid = gap.abs() >= min_gap
    if valid.sum() == 0:
        valid = torch.ones_like(gap, dtype=torch.bool)
    sign = torch.sign(gap).clamp(min=-1, max=1)
    pa = pred.gather(1, idx_a)
    pb = pred.gather(1, idx_b)
    signed_margin = (pa - pb) * sign
    raw = F.softplus(-signed_margin / temperature) * temperature
    weights = gap.abs().clamp_min(min_gap)
    loss = (raw[valid] * weights[valid]).mean()
    acc = (signed_margin[valid] > 0).float().mean().item()
    return loss, acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    shards: list[Path],
    *,
    target_key: str,
    device: torch.device,
    batch_size: int,
    max_samples: int,
    pairs_per_sample: int,
    temperature: float,
    min_gap: float,
    seed: int,
) -> dict[str, float]:
    model.eval()
    losses = []
    accs = []
    overlaps: dict[str, list[float]] = {f"top{k}": [] for k in (10, 30, 50, 70)}
    batch: list[dict] = []
    seen = 0
    for rec in iter_records(shards, seed=seed, max_samples=max_samples, shuffle=False):
        batch.append(rec)
        if len(batch) < batch_size:
            continue
        x, y = to_batch(batch, target_key, device)
        pred = model(x)
        loss, acc = pairwise_rank_loss(
            pred, y, pairs_per_sample=pairs_per_sample, temperature=temperature, min_gap=min_gap
        )
        losses.append(float(loss.item()))
        accs.append(float(acc))
        ntok = y.shape[1]
        for keep in (10, 30, 50, 70):
            k = max(1, int(round(ntok * keep / 100.0)))
            pidx = pred.topk(k, dim=1).indices
            tidx = y.topk(k, dim=1).indices
            pmask = torch.zeros_like(y, dtype=torch.bool).scatter_(1, pidx, True)
            tmask = torch.zeros_like(y, dtype=torch.bool).scatter_(1, tidx, True)
            ov = (pmask & tmask).float().sum(dim=1) / float(k)
            overlaps[f"top{keep}"].extend(ov.detach().cpu().tolist())
        seen += len(batch)
        batch = []
    if batch:
        x, y = to_batch(batch, target_key, device)
        pred = model(x)
        loss, acc = pairwise_rank_loss(
            pred, y, pairs_per_sample=pairs_per_sample, temperature=temperature, min_gap=min_gap
        )
        losses.append(float(loss.item()))
        accs.append(float(acc))
        ntok = y.shape[1]
        for keep in (10, 30, 50, 70):
            k = max(1, int(round(ntok * keep / 100.0)))
            pidx = pred.topk(k, dim=1).indices
            tidx = y.topk(k, dim=1).indices
            pmask = torch.zeros_like(y, dtype=torch.bool).scatter_(1, pidx, True)
            tmask = torch.zeros_like(y, dtype=torch.bool).scatter_(1, tidx, True)
            ov = (pmask & tmask).float().sum(dim=1) / float(k)
            overlaps[f"top{keep}"].extend(ov.detach().cpu().tolist())
        seen += len(batch)
    metrics = {
        "loss": float(np.mean(losses)) if losses else math.nan,
        "pair_acc": float(np.mean(accs)) if accs else math.nan,
        "num_eval": float(seen),
    }
    for key, vals in overlaps.items():
        metrics[f"{key}_overlap"] = float(np.mean(vals)) if vals else math.nan
    overlap_vals = [metrics[f"top{k}_overlap"] for k in (10, 30, 50, 70)]
    metrics["overlap_mean"] = float(np.mean(overlap_vals))
    return metrics


def split_shards(shards: list[Path], val_fraction: float) -> tuple[list[Path], list[Path]]:
    if len(shards) <= 1 or val_fraction <= 0:
        return shards, shards[-1:]
    n_val = max(1, int(round(len(shards) * val_fraction)))
    return shards[:-n_val], shards[-n_val:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--target_key", default="v3mix", choices=["v1", "v2", "v3mix"])
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--pairs_per_sample", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--min_gap", type=float, default=1e-4)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_eval_samples", type=int, default=1024)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save_every", type=int, default=1)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    label_dir = Path(args.label_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    shards = find_shards(label_dir)
    train_shards, val_shards = split_shards(shards, args.val_fraction)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = CogACTGate(hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    config = vars(args).copy()
    config.update(
        {
            "num_shards": len(shards),
            "num_train_shards": len(train_shards),
            "num_val_shards": len(val_shards),
            "model": "CogACTGate",
            "loss": "pairwise_rank_only",
        }
    )
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2), flush=True)

    best_overlap = -1.0
    best_epoch = -1
    history: list[dict] = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        batch: list[dict] = []
        losses = []
        accs = []
        n_train = 0
        for rec in iter_records(
            train_shards,
            seed=args.seed + epoch,
            max_samples=args.max_train_samples,
            shuffle=True,
        ):
            batch.append(rec)
            if len(batch) < args.batch_size:
                continue
            x, y = to_batch(batch, args.target_key, device)
            pred = model(x)
            loss, acc = pairwise_rank_loss(
                pred,
                y,
                pairs_per_sample=args.pairs_per_sample,
                temperature=args.temperature,
                min_gap=args.min_gap,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
            accs.append(float(acc))
            n_train += len(batch)
            batch = []
        if batch:
            x, y = to_batch(batch, args.target_key, device)
            pred = model(x)
            loss, acc = pairwise_rank_loss(
                pred,
                y,
                pairs_per_sample=args.pairs_per_sample,
                temperature=args.temperature,
                min_gap=args.min_gap,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
            accs.append(float(acc))
            n_train += len(batch)

        metrics = evaluate(
            model,
            val_shards,
            target_key=args.target_key,
            device=device,
            batch_size=args.batch_size,
            max_samples=args.max_eval_samples,
            pairs_per_sample=max(128, args.pairs_per_sample // 2),
            temperature=args.temperature,
            min_gap=args.min_gap,
            seed=args.seed,
        )
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else math.nan,
            "train_pair_acc": float(np.mean(accs)) if accs else math.nan,
            "num_train": n_train,
            "elapsed_s": time.time() - t0,
            **{f"val_{k}": v for k, v in metrics.items()},
        }
        history.append(row)
        with (out / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("[epoch]", json.dumps(row, ensure_ascii=False), flush=True)

        if metrics["overlap_mean"] > best_overlap:
            best_overlap = metrics["overlap_mean"]
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "metrics": metrics,
                },
                out / "best_gate.pt",
            )
        if args.save_every > 0 and epoch % args.save_every == 0:
            torch.save(
                {"model_state_dict": model.state_dict(), "config": config, "epoch": epoch, "metrics": metrics},
                out / f"epoch_{epoch:03d}.pt",
            )

    summary = {
        "best_epoch": best_epoch,
        "best_overlap_mean": best_overlap,
        "num_epochs": args.epochs,
        "elapsed_s": time.time() - t0,
        "best_checkpoint": str(out / "best_gate.pt"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[done]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
