#!/usr/bin/env python3
"""Full-epoch Gate training from feature-cache shards.

This trainer is a middle ground between the old full-cache training and the
new rolling/streaming trainer:

* every epoch sees the whole selected shard set again, like old full-cache
  epoch training;
* shards are loaded one at a time, so we do not concatenate 40-120GB tensors
  into CPU memory;
* validation samples are held fixed across epochs for stable overlap tracking.

It is intended for checking whether rolling-buffer training introduces recent
sample bias, without changing labels, Gate architecture, or loss.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.gate import GateConfig, GateMLP, gate_loss, overlap_at_keep, save_checkpoint, write_json  # noqa: E402
from causal_pruning.common.train_gate_rolling_from_shards import load_records, shard_files, stack_batch  # noqa: E402

_INDEX_CACHE: Dict[Path, Dict[str, int]] = {}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Full-epoch Gate training by scanning cache shards.")
    p.add_argument("--shard_dirs", nargs="+", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20260705)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.04)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--dist_weight", type=float, default=0.0)
    p.add_argument("--subset_weight", type=float, default=0.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--pairs_per_camera", type=int, default=1024)
    p.add_argument("--rank_margin", type=float, default=0.05)
    p.add_argument("--rank_strategy", choices=["hard_pairwise", "multi_keep_boundary", "all_rank_pairwise"], default="all_rank_pairwise")
    p.add_argument("--rank_scope", choices=["global", "per_camera"], default="global")
    p.add_argument("--keep_ratios", default="0.9,0.7,0.5,0.3,0.1")
    p.add_argument("--keep_weights", default="0.10,0.15,0.20,0.25,0.30")
    p.add_argument("--rank_temperature", type=float, default=0.2)
    p.add_argument("--boundary_width", type=float, default=0.15)
    p.add_argument("--boundary_boost", type=float, default=4.0)
    p.add_argument("--gap_weight", type=float, default=1.0)
    p.add_argument("--val_fraction", type=float, default=0.10)
    p.add_argument("--max_records", type=int, default=0)
    p.add_argument("--max_val_samples", type=int, default=2048)
    p.add_argument("--max_train_samples", type=int, default=0)
    p.add_argument("--sample_strategy", choices=["prefix", "uniform"], default="prefix")
    p.add_argument("--eval_every_epoch", type=int, default=1)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--torch_load_mmap", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def append_jsonl(path: Path, row: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def compute_loss(model: GateMLP, batch: Dict[str, torch.Tensor], args: argparse.Namespace):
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
    return logits, loss, parts


def shard_len_from_index(path: Path) -> Optional[int]:
    index_path = path.parent.parent / "index.json"
    if not index_path.exists():
        return None
    index_path = index_path.resolve()
    if index_path not in _INDEX_CACHE:
        obj = json.load(open(index_path, "r", encoding="utf-8"))
        by_file: Dict[str, int] = {}
        for row in obj.get("shards", []):
            name = row.get("file")
            if name is None:
                continue
            n = row.get("num_samples", row.get("num_records"))
            if n is not None:
                by_file[str(name)] = int(n)
        _INDEX_CACHE[index_path] = by_file
    by_file = _INDEX_CACHE[index_path]
    if path.name in by_file:
        return by_file[path.name]
    return None


def shard_len(path: Path, args: argparse.Namespace) -> int:
    from_index = shard_len_from_index(path)
    if from_index is not None:
        return int(from_index)
    kwargs = {"map_location": "cpu", "weights_only": False}
    if args.torch_load_mmap:
        kwargs["mmap"] = True
    shard = torch.load(path, **kwargs)
    if isinstance(shard, dict) and "records" in shard:
        return int(len(shard["records"]))
    if isinstance(shard, dict) and "teacher" in shard:
        return int(shard["teacher"].shape[0])
    if isinstance(shard, dict) and "token_feat" in shard:
        return int(shard["token_feat"].shape[0])
    raise ValueError(f"Unsupported shard schema for length: {path}")


def enumerate_record_keys(paths: Sequence[Path], args: argparse.Namespace) -> List[Tuple[str, int]]:
    keys: List[Tuple[str, int]] = []
    for path in paths:
        n = shard_len(path, args)
        keys.extend((str(path), i) for i in range(n))
    return keys


def select_fixed_keys(paths: Sequence[Path], args: argparse.Namespace) -> List[Tuple[str, int]]:
    all_keys = enumerate_record_keys(paths, args)
    cap = int(args.max_records or 0)
    if cap <= 0 or cap >= len(all_keys):
        return all_keys
    if args.sample_strategy == "prefix":
        return all_keys[:cap]
    # Uniform fixed-interval selection over the round-robin suite/shard order.
    # This approximates the old fixed-interval frame sampling spirit while
    # keeping the selected subset deterministic across epochs.
    idxs = np.linspace(0, len(all_keys) - 1, num=cap, dtype=np.int64)
    # np.linspace can duplicate indices when cap is tiny; deduplicate and fill
    # deterministically if needed.
    seen = set()
    selected = []
    for idx in idxs.tolist():
        if idx not in seen:
            seen.add(idx)
            selected.append(all_keys[idx])
    if len(selected) < cap:
        for idx, key in enumerate(all_keys):
            if idx not in seen:
                selected.append(key)
                if len(selected) >= cap:
                    break
    return selected


def load_record_by_key(path_s: str, idx: int, args: argparse.Namespace) -> Dict:
    records = load_records(Path(path_s), args)
    return records[int(idx)]


def build_fixed_sample_plan(paths: Sequence[Path], args: argparse.Namespace) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]], int]:
    """Choose a deterministic fixed subset before training.

    Scale ablations must train on the same 5K/10K/20K samples at every epoch.
    The old implementation capped each epoch after `max_records` while the
    shard order was shuffled, so the effective subset could change across
    epochs.  Here we scan once in round-robin shard order, freeze the selected
    record keys, then only shuffle this fixed key list during each epoch.
    """
    rng = random.Random(args.seed)
    selected_keys = select_fixed_keys(paths, args)
    val_keys: List[Tuple[str, int]] = []
    max_val = max(1, int(args.max_val_samples))
    target_val = min(max_val, max(1, int(round(len(selected_keys) * float(args.val_fraction)))))
    if target_val >= len(selected_keys):
        val_positions = set(range(len(selected_keys)))
    else:
        # Stable, approximately uniform validation coverage over the selected set.
        val_positions = set(np.linspace(0, len(selected_keys) - 1, num=target_val, dtype=np.int64).tolist())
        while len(val_positions) < target_val:
            val_positions.add(rng.randrange(len(selected_keys)))
    by_path: Dict[str, List[Tuple[int, int]]] = {}
    for pos in sorted(val_positions):
        path_s, idx = selected_keys[pos]
        by_path.setdefault(path_s, []).append((pos, idx))
        val_keys.append((path_s, idx))
    return selected_keys, val_keys, len(selected_keys)


def iter_train_batches(
    paths: Sequence[Path],
    train_keys: Sequence[Tuple[str, int]],
    args: argparse.Namespace,
    epoch: int,
) -> Iterable[List[Dict]]:
    rng = random.Random(args.seed + epoch * 1009)
    keys = list(train_keys)
    if args.max_train_samples:
        keys = keys[: int(args.max_train_samples)]
    rng.shuffle(keys)
    by_path: Dict[str, List[int]] = {}
    for path_s, idx in keys:
        by_path.setdefault(path_s, []).append(idx)
    path_order = list(by_path)
    rng.shuffle(path_order)
    for path_s in path_order:
        records = load_records(Path(path_s), args)
        idxs = list(by_path[path_s])
        rng.shuffle(idxs)
        batch: List[Dict] = []
        for i in idxs:
            batch.append(records[i])
            if len(batch) >= args.batch_size:
                yield batch
                batch = []
        if batch:
            yield batch


@torch.no_grad()
def evaluate(model: GateMLP, val_keys: Sequence[Tuple[str, int]], args: argparse.Namespace, device: torch.device) -> Dict:
    model.eval()
    losses = []
    overlaps = {0.9: [], 0.7: [], 0.5: [], 0.3: [], 0.1: []}
    by_path: Dict[str, List[int]] = {}
    for path_s, idx in val_keys:
        by_path.setdefault(path_s, []).append(int(idx))
    n_seen = 0
    for path_s, idxs in by_path.items():
        records = load_records(Path(path_s), args)
        batch_records: List[Dict] = []
        for idx in idxs:
            batch_records.append(records[int(idx)])
            if len(batch_records) >= args.batch_size:
                batch = stack_batch(batch_records, device)
                logits, loss, _ = compute_loss(model, batch, args)
                losses.append(float(loss.detach().cpu()))
                for keep in overlaps:
                    overlaps[keep].append(overlap_at_keep(logits, batch["teacher"], batch["cam_id"], keep))
                n_seen += len(batch_records)
                batch_records = []
        if batch_records:
            batch = stack_batch(batch_records, device)
            logits, loss, _ = compute_loss(model, batch, args)
            losses.append(float(loss.detach().cpu()))
            for keep in overlaps:
                overlaps[keep].append(overlap_at_keep(logits, batch["teacher"], batch["cam_id"], keep))
            n_seen += len(batch_records)
    out = {"val_loss": float(np.mean(losses)) if losses else float("nan"), "val_samples": int(n_seen)}
    for keep, vals in overlaps.items():
        out[f"overlap_keep_{keep:.1f}"] = float(np.mean(vals)) if vals else float("nan")
    out["overlap_mean"] = float(np.nanmean([v for k, v in out.items() if k.startswith("overlap_keep_")]))
    model.train()
    return out


def make_scheduler(opt, total_steps: int, warmup_ratio: float):
    warmup = int(total_steps * float(warmup_ratio))

    def lr_lambda(step: int):
        if total_steps <= 0:
            return 1.0
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        progress = float(step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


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
    epoch_path = out_dir / "epoch_metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    epoch_path.write_text("", encoding="utf-8")

    paths = shard_files(args.shard_dirs)
    if not paths:
        raise RuntimeError("No shard_*.pt files found.")
    if args.dry_run:
        paths = paths[:1]
    print("[config] " + json.dumps({**vars(args), "num_shards": len(paths)}, ensure_ascii=False, indent=2), flush=True)

    t0 = time.perf_counter()
    selected_keys, val_keys_l, total_records = build_fixed_sample_plan(paths, args)
    val_keys = set(val_keys_l)
    train_keys = [k for k in selected_keys if k not in val_keys]
    probe = load_record_by_key(*selected_keys[0], args) if selected_keys else load_records(paths[0], args)[0]
    token_dim = int(probe["token_feat"].shape[-1])
    n_vis = int(probe["token_feat"].shape[0])
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = GateMLP(GateConfig(token_dim=token_dim, hidden_dim=args.hidden_dim, dropout=args.dropout)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    approx_train = max(1, len(train_keys))
    if args.max_train_samples:
        approx_train = min(approx_train, args.max_train_samples)
    steps_per_epoch = max(1, int(np.ceil(approx_train / max(1, args.batch_size))))
    scheduler = make_scheduler(opt, steps_per_epoch * max(1, args.epochs), args.warmup_ratio)

    init_meta = {
        "token_dim": token_dim,
        "n_vis": n_vis,
        "num_shards": len(paths),
        "total_records_scan": total_records,
        "fixed_selected_records": len(selected_keys),
        "val_samples": len(val_keys_l),
        "approx_train": approx_train,
        "setup_s": time.perf_counter() - t0,
    }
    save_checkpoint(out_dir / "init.pt", model, opt, 0, init_meta, extra={"args": vars(args)})
    print("[setup] " + json.dumps(init_meta, ensure_ascii=False), flush=True)

    best = -1.0
    global_step = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        epoch_t0 = time.perf_counter()
        rows = []
        for batch_records in iter_train_batches(paths, train_keys, args, epoch):
            load_t0 = time.perf_counter()
            batch = stack_batch(batch_records, device)
            load_s = time.perf_counter() - load_t0
            train_t0 = time.perf_counter()
            _, loss, parts = compute_loss(model, batch, args)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            scheduler.step()
            train_s = time.perf_counter() - train_t0
            global_step += 1
            rows.append(parts)
            if global_step % max(1, args.log_every) == 0 or global_step == 1:
                row = {
                    "type": "train_step",
                    "epoch": epoch,
                    "global_step": global_step,
                    "lr": float(opt.param_groups[0]["lr"]),
                    "batch_size": len(batch_records),
                    "loss": float(parts["loss"]),
                    "rank_loss": float(parts["rank_loss"]),
                    "dist_loss": float(parts["dist_loss"]),
                    "subset_loss": float(parts.get("subset_loss", 0.0)),
                    "stack_to_gpu_s": load_s,
                    "train_s": train_s,
                    "time_unix": time.time(),
                }
                append_jsonl(metrics_path, row)
                print("[train_step] " + json.dumps(row, ensure_ascii=False), flush=True)
            if args.dry_run:
                break

        if epoch % max(1, args.eval_every_epoch) == 0:
            val = evaluate(model, val_keys_l, args, device)
        else:
            val = {"val_loss": float("nan"), "val_samples": len(val_keys_l), "overlap_mean": float("nan")}
        epoch_row = {
            "type": "epoch",
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": float(np.mean([r["loss"] for r in rows])) if rows else float("nan"),
            **val,
            "lr": float(opt.param_groups[0]["lr"]),
            "epoch_s": time.perf_counter() - epoch_t0,
            "time_unix": time.time(),
        }
        append_jsonl(epoch_path, epoch_row)
        history.append(epoch_row)
        write_json(out_dir / "history.json", {"history": history})
        save_checkpoint(out_dir / "last.pt", model, opt, epoch, epoch_row, extra={"args": vars(args)})
        if float(val.get("overlap_mean", -1.0)) > best:
            best = float(val["overlap_mean"])
            save_checkpoint(out_dir / "best.pt", model, opt, epoch, epoch_row, extra={"args": vars(args)})
        print("[epoch] " + json.dumps(epoch_row, ensure_ascii=False), flush=True)
        if args.dry_run:
            break
    summary = {
        "best_overlap_mean": best,
        "final": history[-1] if history else {},
        "elapsed_s": time.perf_counter() - t0,
        "num_shards": len(paths),
        "total_records_scan": total_records,
        "fixed_selected_records": len(selected_keys),
        "val_samples": len(val_keys_l),
        "approx_train": approx_train,
    }
    write_json(out_dir / "summary.json", summary)
    print("[done] " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
