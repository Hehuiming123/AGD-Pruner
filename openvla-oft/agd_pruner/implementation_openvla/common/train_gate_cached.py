#!/usr/bin/env python3
"""Train OpenVLA-OFT Gate from pre-extracted feature cache.

This is the OpenVLA-OFT counterpart of the StarVLA cached Gate trainer.  It
loads frozen VLA features once, splits by episode when metadata is available,
logs train-step timing/loss trends, and saves init/last/best checkpoints.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.gate import GateConfig, GateMLP, gate_loss, overlap_at_keep, save_checkpoint, write_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", default="openvla_gate_cached")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20260515)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--dist_weight", type=float, default=0.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--pairs_per_camera", type=int, default=128)
    p.add_argument("--rank_margin", type=float, default=0.1)
    p.add_argument("--rank_strategy", choices=["hard_pairwise", "multi_keep_boundary", "all_rank_pairwise"], default="hard_pairwise")
    p.add_argument("--keep_ratios", type=str, default="0.9,0.7,0.5,0.3")
    p.add_argument("--keep_weights", type=str, default="0.1,0.2,0.3,0.4")
    p.add_argument("--rank_temperature", type=float, default=0.2)
    p.add_argument("--boundary_width", type=float, default=0.15)
    p.add_argument("--boundary_boost", type=float, default=4.0)
    p.add_argument("--gap_weight", type=float, default=1.0)
    p.add_argument("--rank_scope", choices=["global", "per_camera"], default="global")
    p.add_argument("--subset_weight", type=float, default=0.0)
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_val_samples", type=int, default=None)
    p.add_argument("--shuffle_mode", choices=["episode", "global"], default="episode")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--no_tqdm", action="store_true")
    p.add_argument("--save_every_epoch", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def append_jsonl(path: Path, row: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_feature_cache(cache_dir: str):
    cache_path = Path(cache_dir)
    index_path = cache_path / "index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing cache index: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = index.get("shards", [])
    if not shards:
        raise RuntimeError(f"No shards in {index_path}")

    pieces = defaultdict(list)
    metas = []
    for info in shards:
        path = cache_path / "shards" / info["file"]
        shard = torch.load(path, map_location="cpu", weights_only=False)
        for key in ["token_feat", "pos", "cam_id", "instr_embed", "state", "teacher"]:
            pieces[key].append(shard[key])
        if "subset_teacher" in shard:
            pieces["subset_teacher"].append(shard["subset_teacher"])
        metas.extend(shard.get("meta", [{} for _ in range(shard["teacher"].shape[0])]))

    data = {key: torch.cat(vals, dim=0).contiguous() for key, vals in pieces.items()}
    n = int(data["teacher"].shape[0])
    if len(metas) != n:
        raise ValueError(f"Cache meta length mismatch: {len(metas)} vs {n}")
    return data, metas, index


def split_indices_by_episode(metas: Sequence[Dict], val_fraction: float, seed: int):
    keys = sorted({(m.get("suite", "unknown"), int(m.get("episode_index", i))) for i, m in enumerate(metas)})
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = max(1, int(round(len(keys) * float(val_fraction))))
    val_keys = set(keys[:n_val])
    train, val = [], []
    for i, meta in enumerate(metas):
        key = (meta.get("suite", "unknown"), int(meta.get("episode_index", i)))
        (val if key in val_keys else train).append(i)
    return train, val


def ordered_indices(indices: Sequence[int], metas: Sequence[Dict], shuffle: bool, seed: int, mode: str):
    rng = random.Random(seed)
    if mode == "global":
        out = list(indices)
        if shuffle:
            rng.shuffle(out)
        return out
    grouped = defaultdict(list)
    for idx in indices:
        meta = metas[idx]
        grouped[(meta.get("suite", "unknown"), int(meta.get("episode_index", idx)))].append(idx)
    keys = list(grouped.keys())
    if shuffle:
        rng.shuffle(keys)
        for key in keys:
            rng.shuffle(grouped[key])
    out = []
    for key in keys:
        out.extend(grouped[key])
    return out


def batch_iter(indices: Sequence[int], metas: Sequence[Dict], batch_size: int, shuffle: bool, seed: int, mode: str):
    ordered = ordered_indices(indices, metas, shuffle=shuffle, seed=seed, mode=mode)
    for start in range(0, len(ordered), batch_size):
        yield ordered[start : start + batch_size]


def make_batch(data: Dict[str, torch.Tensor], idxs: Sequence[int], device: torch.device):
    idx = torch.as_tensor(idxs, dtype=torch.long)
    batch = {
        "token_feat": data["token_feat"][idx].to(device=device, dtype=torch.float32, non_blocking=True),
        "pos": data["pos"][idx].to(device=device, dtype=torch.float32, non_blocking=True),
        "cam_id": data["cam_id"][idx].to(device=device, dtype=torch.long, non_blocking=True),
        "instr_embed": data["instr_embed"][idx].to(device=device, dtype=torch.float32, non_blocking=True),
        "state": data["state"][idx].to(device=device, dtype=torch.float32, non_blocking=True),
        "teacher": data["teacher"][idx].to(device=device, dtype=torch.float32, non_blocking=True),
    }
    if "subset_teacher" in data:
        batch["subset_teacher"] = data["subset_teacher"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
    return batch


def make_scheduler(optimizer, total_steps: int, warmup_ratio: float):
    warmup = int(total_steps * float(warmup_ratio))

    def lr_lambda(step: int):
        if total_steps <= 0:
            return 1.0
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        progress = float(step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate(model: GateMLP, data, metas, val_indices, args):
    model.eval()
    subset = list(val_indices)
    if args.max_val_samples is not None:
        subset = subset[: args.max_val_samples]
    losses = []
    overlaps = {0.9: [], 0.7: [], 0.5: [], 0.3: [], 0.1: []}
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for idxs in batch_iter(subset, metas, args.batch_size, shuffle=False, seed=args.seed, mode=args.shuffle_mode):
        batch = make_batch(data, idxs, device)
        logits = model(batch["token_feat"], batch["pos"], batch["cam_id"], batch["instr_embed"], batch["state"])
        loss, _ = gate_loss(
            logits,
            batch["teacher"],
            batch["cam_id"],
            subset_teacher=batch.get("subset_teacher"),
            dist_weight=args.dist_weight,
            subset_weight=args.subset_weight,
            temperature=args.temperature,
            pairs_per_camera=args.pairs_per_camera,
            margin=args.rank_margin,
            rank_strategy=args.rank_strategy,
            keep_ratios=args.keep_ratios,
            keep_weights=args.keep_weights,
            rank_temperature=args.rank_temperature,
            boundary_width=args.boundary_width,
            boundary_boost=args.boundary_boost,
            gap_weight=args.gap_weight,
            rank_scope=args.rank_scope,
        )
        losses.append(float(loss.detach().cpu()))
        for keep in overlaps:
            overlaps[keep].append(overlap_at_keep(logits, batch["teacher"], batch["cam_id"], keep))
        if args.dry_run:
            break
    out = {"val_loss": float(np.mean(losses)) if losses else float("nan")}
    for keep, vals in overlaps.items():
        out[f"overlap_keep_{keep:.1f}"] = float(np.mean(vals)) if vals else float("nan")
    out["overlap_mean"] = float(np.mean([out[k] for k in out if k.startswith("overlap_keep_")]))
    model.train()
    return out


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.output_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "args.json", vars(args))
    metrics_path = out_dir / "train_metrics.jsonl"
    epoch_metrics_path = out_dir / "epoch_metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    epoch_metrics_path.write_text("", encoding="utf-8")

    print("[config] " + json.dumps(vars(args), ensure_ascii=False, indent=2), flush=True)
    t0 = time.perf_counter()
    data, metas, cache_index = load_feature_cache(args.cache_dir)
    print(
        "[cache] "
        + json.dumps(
            {
                "cache_dir": args.cache_dir,
                "num_samples": len(metas),
                "token_shape": list(data["token_feat"].shape),
                "load_s": time.perf_counter() - t0,
                "cache_dtype": str(data["token_feat"].dtype),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    train_indices, val_indices = split_indices_by_episode(metas, args.val_fraction, args.seed)
    if not train_indices or not val_indices:
        all_indices = list(range(len(metas)))
        random.Random(args.seed).shuffle(all_indices)
        n_val = max(1, int(round(len(all_indices) * float(args.val_fraction))))
        val_indices = sorted(all_indices[:n_val])
        train_indices = sorted(all_indices[n_val:])
    if args.max_train_samples is not None:
        train_indices = train_indices[: args.max_train_samples]
    if args.max_val_samples is not None:
        val_indices = val_indices[: args.max_val_samples]
    if args.dry_run:
        train_indices = train_indices[: max(args.batch_size, 8)]
        val_indices = val_indices[: max(args.batch_size, 8)]

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    token_dim = int(data["token_feat"].shape[-1])
    model = GateMLP(GateConfig(token_dim=token_dim, hidden_dim=args.hidden_dim, dropout=args.dropout)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    save_checkpoint(
        out_dir / "init.pt",
        model,
        opt,
        0,
        {"token_dim": token_dim, "num_train": len(train_indices), "num_val": len(val_indices)},
        extra={"args": vars(args), "cache_index": cache_index},
    )

    steps_per_epoch = max(1, int(np.ceil(len(train_indices) / max(1, args.batch_size))))
    total_steps = steps_per_epoch * max(1, args.epochs)
    scheduler = make_scheduler(opt, total_steps, args.warmup_ratio)
    print(
        "[train_start] "
        + json.dumps(
            {
                "run_name": args.run_name,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "steps_per_epoch": steps_per_epoch,
                "total_steps": total_steps,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "warmup_ratio": args.warmup_ratio,
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
                "dist_weight": args.dist_weight,
                "temperature": args.temperature,
                "pairs_per_camera": args.pairs_per_camera,
                "rank_margin": args.rank_margin,
                "rank_strategy": args.rank_strategy,
                "keep_ratios": args.keep_ratios,
                "keep_weights": args.keep_weights,
                "rank_temperature": args.rank_temperature,
                "boundary_width": args.boundary_width,
                "boundary_boost": args.boundary_boost,
                "gap_weight": args.gap_weight,
                "num_train": len(train_indices),
                "num_val": len(val_indices),
                "metrics_path": str(metrics_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    best_overlap = -1.0
    global_step = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        rows = []
        epoch_t0 = time.perf_counter()
        last_log_t = epoch_t0
        iterable = batch_iter(train_indices, metas, args.batch_size, shuffle=True, seed=args.seed + epoch, mode=args.shuffle_mode)
        if not args.no_tqdm:
            iterable = tqdm(iterable, total=steps_per_epoch, desc=f"epoch {epoch}", dynamic_ncols=True, mininterval=1.0)
        for step_in_epoch, idxs in enumerate(iterable, start=1):
            load_t0 = time.perf_counter()
            batch = make_batch(data, idxs, device)
            cache_load_s = time.perf_counter() - load_t0
            train_t0 = time.perf_counter()
            logits = model(batch["token_feat"], batch["pos"], batch["cam_id"], batch["instr_embed"], batch["state"])
            loss, parts = gate_loss(
                logits,
                batch["teacher"],
                batch["cam_id"],
                subset_teacher=batch.get("subset_teacher"),
                dist_weight=args.dist_weight,
                subset_weight=args.subset_weight,
                temperature=args.temperature,
                pairs_per_camera=args.pairs_per_camera,
                margin=args.rank_margin,
                rank_strategy=args.rank_strategy,
                keep_ratios=args.keep_ratios,
                keep_weights=args.keep_weights,
                rank_temperature=args.rank_temperature,
                boundary_width=args.boundary_width,
                boundary_boost=args.boundary_boost,
                gap_weight=args.gap_weight,
                rank_scope=args.rank_scope,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            scheduler.step()
            train_s = time.perf_counter() - train_t0
            global_step += 1
            rows.append(parts)
            if global_step % max(1, args.log_every) == 0 or step_in_epoch == 1:
                now = time.perf_counter()
                row = {
                    "type": "train_step",
                    "epoch": epoch,
                    "step_in_epoch": step_in_epoch,
                    "steps_per_epoch": steps_per_epoch,
                    "global_step": global_step,
                    "lr": float(opt.param_groups[0]["lr"]),
                    "batch_size": len(idxs),
                    "loss": float(parts["loss"]),
                    "rank_loss": float(parts["rank_loss"]),
                    "dist_loss": float(parts["dist_loss"]),
                    "subset_loss": float(parts.get("subset_loss", 0.0)),
                    "cache_load_s": cache_load_s,
                    "train_s": train_s,
                    "step_s": cache_load_s + train_s,
                    "steps_per_s_window": max(1, args.log_every) / max(now - last_log_t, 1e-6),
                    "time_unix": time.time(),
                }
                append_jsonl(metrics_path, row)
                print("[train_step] " + json.dumps(row, ensure_ascii=False), flush=True)
                last_log_t = now
                if not args.no_tqdm:
                    iterable.set_postfix(
                        {
                            "loss": f"{row['loss']:.4f}",
                            "rank": f"{row['rank_loss']:.4f}",
                            "dist": f"{row['dist_loss']:.3f}",
                            "subset": f"{row['subset_loss']:.3f}",
                            "lr": f"{row['lr']:.2e}",
                            "load_s": f"{row['cache_load_s']:.3f}",
                            "train_s": f"{row['train_s']:.3f}",
                        }
                    )
            if args.dry_run:
                break

        val_metrics = evaluate(model, data, metas, val_indices, args)
        epoch_metrics = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": float(np.mean([x["loss"] for x in rows])) if rows else float("nan"),
            **val_metrics,
            "lr": float(opt.param_groups[0]["lr"]),
            "epoch_s": time.perf_counter() - epoch_t0,
            "time_unix": time.time(),
        }
        history.append(epoch_metrics)
        write_json(out_dir / "history.json", {"history": history})
        append_jsonl(epoch_metrics_path, {"type": "epoch", **epoch_metrics})
        save_checkpoint(out_dir / "last.pt", model, opt, epoch, epoch_metrics, extra={"args": vars(args), "cache_index": cache_index})
        if args.save_every_epoch:
            save_checkpoint(out_dir / f"epoch_{epoch:03d}.pt", model, opt, epoch, epoch_metrics, extra={"args": vars(args), "cache_index": cache_index})
        if float(val_metrics["overlap_mean"]) > best_overlap:
            best_overlap = float(val_metrics["overlap_mean"])
            save_checkpoint(out_dir / "best.pt", model, opt, epoch, epoch_metrics, extra={"args": vars(args), "cache_index": cache_index})
        print("[epoch] " + json.dumps(epoch_metrics, ensure_ascii=False), flush=True)
        if args.dry_run:
            print("[dry-run] stopping after one cached train/val pass")
            break
    print(f"[done] checkpoints in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
