#!/usr/bin/env python3
"""Short throughput benchmark for PI0.5 Gate cache layouts."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code_for_analysis.pi05_pruning.gate_aligned import make_pi05_gate
from code_for_analysis.pi05_pruning.train_joint_gate_risk_pi05 import (
    ShardedRecordDataset,
    joint_loss_for_batch,
    load_labels,
    make_loader,
    move_to_device,
    shard_paths,
)


def str2bool(value) -> bool:
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid bool: {value}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--label_dir", required=True)
    p.add_argument("--split_manifest", required=True)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=60)
    p.add_argument("--warmup_batches", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20260515)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--dist_weight", type=float, default=0.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--pairs_per_camera", type=int, default=2048)
    p.add_argument("--rank_margin", type=float, default=0.05)
    p.add_argument("--rank_strategy", default="all_rank_pairwise")
    p.add_argument("--keep_ratios", default="0.9,0.7,0.5,0.3,0.1")
    p.add_argument("--keep_weights", default="0.05,0.15,0.30,0.50,0.70")
    p.add_argument("--rank_temperature", type=float, default=0.2)
    p.add_argument("--boundary_width", type=float, default=0.15)
    p.add_argument("--boundary_boost", type=float, default=4.0)
    p.add_argument("--gap_weight", type=float, default=1.0)
    p.add_argument("--rank_scope", default="global")
    p.add_argument("--train_risk_head", type=str2bool, default=False)
    p.add_argument("--risk_weight", type=float, default=0.0)
    p.add_argument("--prefetch_factor", type=int, default=2)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    labels = load_labels(Path(args.label_dir))
    paths = shard_paths(Path(args.cache_dir))
    split = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
    train_keys = set(split["train_episode_keys"])
    first = torch.load(paths[0], map_location="cpu", weights_only=False)["records"][0]
    model = make_pi05_gate(token_dim=int(first["token_feat"].shape[-1]), hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    ds = ShardedRecordDataset(paths, labels, train_keys, seed=args.seed + 123)
    loader = make_loader(ds, argparse.Namespace(batch_size=args.batch_size, dataloader_num_workers=args.num_workers, prefetch_factor=args.prefetch_factor))

    batch_times = []
    total_seen = 0
    t0 = time.perf_counter()
    measured_t0 = None
    for step, batch_cpu in enumerate(loader, 1):
        if step == args.warmup_batches + 1:
            measured_t0 = time.perf_counter()
        bt = time.perf_counter()
        batch = move_to_device(batch_cpu, device)
        loss, _, _ = joint_loss_for_batch(model, None, batch, args)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        batch_times.append(time.perf_counter() - bt)
        total_seen += int(batch["token_feat"].shape[0])
        if step >= args.num_batches:
            break

    measured_t1 = time.perf_counter()
    warmup = min(args.warmup_batches, len(batch_times))
    measured_batches = max(1, len(batch_times) - warmup)
    measured_s = measured_t1 - (measured_t0 or t0)
    out = {
        "cache_dir": str(args.cache_dir),
        "num_shards": len(paths),
        "num_batches": len(batch_times),
        "warmup_batches": warmup,
        "measured_batches": measured_batches,
        "total_s": time.perf_counter() - t0,
        "measured_s": measured_s,
        "batch_s_mean_after_warmup": float(np.mean(batch_times[warmup:])),
        "samples_per_s_after_warmup": float((measured_batches * args.batch_size) / max(measured_s, 1e-6)),
        "estimated_epoch_train_s": float((int(split["num_train_samples"]) / args.batch_size) * np.mean(batch_times[warmup:])),
        "pid": os.getpid(),
    }
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
