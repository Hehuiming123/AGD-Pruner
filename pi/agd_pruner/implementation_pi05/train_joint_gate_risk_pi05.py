#!/usr/bin/env python3
"""Fast PI0.5 Gate/Risk training from sharded feature cache.

This is the DataLoader version of ``train_gate_streaming_from_cache.py``.  It
keeps the same model, loss, validation metrics, and checkpoint format, but
streams cache records through PyTorch workers with pinned-memory batches.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from code_for_analysis.pi05_pruning.gate_aligned import make_pi05_gate, save_checkpoint, write_json
from code_for_analysis.pi05_pruning.train_gate_streaming_from_cache import (
    append_jsonl,
    evaluate,
    joint_loss_for_batch,
    key,
    load_labels,
    scheduler,
)

ROOT = Path(__file__).resolve().parents[2]
OPENVLA_OFT = ROOT / "openvla-oft"
if str(OPENVLA_OFT) not in sys.path:
    sys.path.insert(0, str(OPENVLA_OFT))

from causal_pruning.common.risk import RiskHead, RiskHeadConfig, save_risk_head  # noqa: E402


def str2bool(value) -> bool:
    if isinstance(value, bool):
        return value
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
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", required=True)
    p.add_argument("--split_manifest", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.04)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=20260515)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dist_weight", type=float, default=0.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--pairs_per_camera", type=int, default=512)
    p.add_argument("--rank_margin", type=float, default=0.05)
    p.add_argument("--rank_strategy", choices=["hard_pairwise", "multi_keep_boundary", "all_rank_pairwise"], default="multi_keep_boundary")
    p.add_argument("--keep_ratios", default="0.9,0.7,0.5,0.3,0.1")
    p.add_argument("--keep_weights", default="0.05,0.15,0.30,0.50,0.70")
    p.add_argument("--rank_temperature", type=float, default=0.2)
    p.add_argument("--boundary_width", type=float, default=0.15)
    p.add_argument("--boundary_boost", type=float, default=4.0)
    p.add_argument("--gap_weight", type=float, default=1.0)
    p.add_argument("--rank_scope", choices=["global", "per_camera"], default="global")
    p.add_argument("--max_val_samples", type=int, default=8192)
    p.add_argument("--train_risk_head", type=str2bool, nargs="?", const=True, default=False)
    p.add_argument("--risk_weight", type=float, default=0.0)
    p.add_argument("--risk_hidden_dim", type=int, default=64)
    p.add_argument("--risk_dropout", type=float, default=0.05)
    p.add_argument("--risk_active_threshold", type=float, default=0.50)
    p.add_argument("--risk_view_target_weight", type=float, default=1.0)
    p.add_argument("--risk_semantic_target_weight", type=float, default=1.0)
    p.add_argument("--risk_prune_rates", default="0.3,0.5,0.7,0.9")
    p.add_argument("--dataloader_num_workers", type=int, default=4)
    p.add_argument("--prefetch_factor", type=int, default=2)
    p.add_argument("--preload_to_ram", type=str2bool, nargs="?", const=True, default=False)
    p.add_argument("--log_every_steps", type=int, default=0)
    return p.parse_args()


def shard_paths(cache_dir: Path) -> list[Path]:
    index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    base = cache_dir / "shards"
    if not base.exists():
        base = cache_dir
    return [base / item["file"] for item in index["shards"]]


def _record_to_sample(record: dict, teacher: torch.Tensor) -> dict:
    return {
        "token_feat": record["token_feat"],
        "pos": record["pos"].float(),
        "cam_id": record["cam_id"].long(),
        "instr_embed": record["instr_embed"],
        "state": record["state"].float()[:7],
        "teacher": teacher.float(),
        "valid": torch.as_tensor(record.get("valid_token_mask", record["meta"]["visual_valid_mask"]), dtype=torch.bool),
    }


class ShardedRecordDataset(IterableDataset):
    def __init__(
        self,
        paths: list[Path],
        labels: dict[int, torch.Tensor],
        episode_keys: set[str],
        *,
        seed: int,
    ) -> None:
        super().__init__()
        self.paths = [Path(p) for p in paths]
        self.labels = labels
        self.episode_keys = set(episode_keys)
        self.seed = int(seed)

    def __iter__(self) -> Iterable[dict]:
        worker = get_worker_info()
        worker_id = 0 if worker is None else int(worker.id)
        num_workers = 1 if worker is None else int(worker.num_workers)
        rng = random.Random(self.seed + 1009 * worker_id)
        ordered = list(self.paths)
        rng.shuffle(ordered)
        ordered = ordered[worker_id::num_workers]
        for path in ordered:
            records = torch.load(path, map_location="cpu", weights_only=False)["records"]
            rng.shuffle(records)
            for record in records:
                meta = record["meta"]
                dataset_index = int(meta["dataset_index"])
                if key(meta) not in self.episode_keys or dataset_index not in self.labels:
                    continue
                yield _record_to_sample(record, self.labels[dataset_index])


def collate_samples(samples: list[dict]) -> dict:
    return {name: torch.stack([row[name] for row in samples], dim=0) for name in samples[0]}


def move_to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for name, value in batch.items():
        if name in {"token_feat", "instr_embed"}:
            out[name] = value.to(device=device, dtype=torch.float32, non_blocking=True)
        else:
            out[name] = value.to(device=device, non_blocking=True)
    return out


def make_loader(dataset: IterableDataset, args: argparse.Namespace) -> DataLoader:
    kwargs = {
        "batch_size": args.batch_size,
        "num_workers": int(args.dataloader_num_workers),
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": collate_samples,
        "drop_last": False,
    }
    if int(args.dataloader_num_workers) > 0:
        kwargs["prefetch_factor"] = max(1, int(args.prefetch_factor))
        kwargs["persistent_workers"] = False
    return DataLoader(dataset, **kwargs)


def stack_records_fast(records: list[dict], labels: dict[int, torch.Tensor], device: torch.device) -> dict:
    batch = {
        "token_feat": torch.stack([r["token_feat"] for r in records], dim=0),
        "pos": torch.stack([r["pos"].float() for r in records], dim=0),
        "cam_id": torch.stack([r["cam_id"].long() for r in records], dim=0),
        "instr_embed": torch.stack([r["instr_embed"] for r in records], dim=0),
        "state": torch.stack([r["state"].float()[:7] for r in records], dim=0),
        "teacher": torch.stack([labels[int(r["meta"]["dataset_index"])].float() for r in records], dim=0),
        "valid": torch.stack(
            [torch.as_tensor(r.get("valid_token_mask", r["meta"]["visual_valid_mask"]), dtype=torch.bool) for r in records],
            dim=0,
        ),
    }
    return move_to_device(batch, device)


def load_records_to_ram(
    paths: list[Path],
    labels: dict[int, torch.Tensor],
    train_keys: set[str],
    val_keys: set[str],
) -> tuple[list[dict], list[dict]]:
    train_records: list[dict] = []
    val_records: list[dict] = []
    t0 = time.perf_counter()
    for i, path in enumerate(paths, 1):
        records = torch.load(path, map_location="cpu", weights_only=False)["records"]
        for record in records:
            meta = record["meta"]
            dataset_index = int(meta["dataset_index"])
            if dataset_index not in labels:
                continue
            episode_key = key(meta)
            if episode_key in train_keys:
                train_records.append(record)
            elif episode_key in val_keys:
                val_records.append(record)
        if i == 1 or i % 10 == 0 or i == len(paths):
            print(
                "[PI05_FAST_GATE_PRELOAD] "
                + json.dumps(
                    {
                        "loaded_shards": i,
                        "num_shards": len(paths),
                        "train_records": len(train_records),
                        "val_records": len(val_records),
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                    }
                ),
                flush=True,
            )
    return train_records, val_records


@torch.no_grad()
def evaluate_records(model, records: list[dict], labels: dict[int, torch.Tensor], args: argparse.Namespace, device: torch.device) -> dict:
    model.eval()
    losses, metrics, seen = [], {f"overlap_keep_{k:.1f}": [] for k in (0.9, 0.7, 0.5, 0.3, 0.1)}, 0
    for start in range(0, min(len(records), args.max_val_samples), args.batch_size):
        rows = records[start : start + args.batch_size]
        if not rows:
            continue
        batch = stack_records_fast(rows, labels, device)
        loss, _, overlap = joint_loss_for_batch(model, None, batch, args)
        losses.append(float(loss.cpu()))
        for name, value in overlap.items():
            metrics[name].append(value)
        seen += len(rows)
    out = {"val_loss": float(np.mean(losses)), "val_samples": seen}
    out.update({name: float(np.mean(values)) for name, values in metrics.items()})
    out["overlap_mean"] = float(np.mean([out[name] for name in metrics]))
    model.train()
    return out


@torch.no_grad()
def evaluate_loader(model, paths: list[Path], labels: dict[int, torch.Tensor], val_keys: set[str], args: argparse.Namespace, device: torch.device) -> dict:
    model.eval()
    losses, metrics, seen = [], {f"overlap_keep_{k:.1f}": [] for k in (0.9, 0.7, 0.5, 0.3, 0.1)}, 0
    val_ds = ShardedRecordDataset(paths, labels, val_keys, seed=args.seed + 99173)
    loader = make_loader(val_ds, args)
    for batch_cpu in loader:
        batch = move_to_device(batch_cpu, device)
        loss, _, overlap = joint_loss_for_batch(model, None, batch, args)
        losses.append(float(loss.cpu()))
        for name, value in overlap.items():
            metrics[name].append(value)
        seen += int(batch["token_feat"].shape[0])
        if seen >= int(args.max_val_samples):
            break
    out = {"val_loss": float(np.mean(losses)), "val_samples": seen}
    out.update({name: float(np.mean(values)) for name, values in metrics.items()})
    out["overlap_mean"] = float(np.mean([out[name] for name in metrics]))
    model.train()
    return out


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    out = Path(args.output_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "args.json", vars(args))
    log = out / "epoch_metrics.jsonl"
    log.write_text("")

    labels = load_labels(Path(args.label_dir))
    paths = shard_paths(Path(args.cache_dir))
    split = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
    train_keys, val_keys = set(split["train_episode_keys"]), set(split["val_episode_keys"])
    first = torch.load(paths[0], map_location="cpu", weights_only=False)["records"][0]
    train_records, val_records = None, None
    if bool(args.preload_to_ram):
        train_records, val_records = load_records_to_ram(paths, labels, train_keys, val_keys)
        first = train_records[0] if train_records else first

    model = make_pi05_gate(token_dim=int(first["token_feat"].shape[-1]), hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    risk_head = None
    params = list(model.parameters())
    if bool(args.train_risk_head) and float(args.risk_weight) > 0:
        risk_head = RiskHead(RiskHeadConfig(hidden_dim=args.risk_hidden_dim, dropout=args.risk_dropout)).to(device)
        params += list(risk_head.parameters())

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    approx_train = int(split["num_train_samples"])
    steps_per_epoch = int(np.ceil(approx_train / args.batch_size))
    sched = scheduler(opt, steps_per_epoch * args.epochs, args.warmup_ratio)
    init_extra = {"args": vars(args), "pi05_state_padding": "7_to_8", "joint_risk": bool(risk_head is not None), "fast_dataloader": True}
    save_checkpoint(out / "init.pt", model.model, opt, 0, {"num_train": approx_train}, extra=init_extra)
    if risk_head is not None:
        save_risk_head(out / "init_risk.pt", risk_head, opt, extra={"args": vars(args), "gate_checkpoint": str(out / "init.pt"), "metrics": {"num_train": approx_train}})

    print(
        "[PI05_FAST_GATE] "
        + json.dumps(
            {
                "cache_dir": str(args.cache_dir),
                "num_shards": len(paths),
                "num_labels": len(labels),
                "num_train": approx_train,
                "batch_size": args.batch_size,
                "workers": args.dataloader_num_workers,
                "preload_to_ram": bool(args.preload_to_ram),
            }
        ),
        flush=True,
    )

    best_overlap, history, global_step = -1.0, [], 0
    for epoch in range(1, args.epochs + 1):
        epoch_t0 = time.perf_counter()
        rows = []
        if train_records is not None:
            ordered_records = list(train_records)
            random.Random(args.seed + epoch).shuffle(ordered_records)
            batch_iter = (ordered_records[start : start + args.batch_size] for start in range(0, len(ordered_records), args.batch_size))
            for record_batch in batch_iter:
                batch = stack_records_fast(record_batch, labels, device)
                loss, parts, _ = joint_loss_for_batch(model, risk_head, batch, args)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                rows.append(parts)
                global_step += 1
                if args.log_every_steps and global_step % int(args.log_every_steps) == 0:
                    print("[PI05_FAST_GATE_PROGRESS] " + json.dumps({"epoch": epoch, "global_step": global_step, "phase": "train"}), flush=True)
        else:
            train_ds = ShardedRecordDataset(paths, labels, train_keys, seed=args.seed + epoch)
            loader = make_loader(train_ds, args)
            for batch_cpu in loader:
                batch = move_to_device(batch_cpu, device)
                loss, parts, _ = joint_loss_for_batch(model, risk_head, batch, args)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                rows.append(parts)
                global_step += 1
                if args.log_every_steps and global_step % int(args.log_every_steps) == 0:
                    print("[PI05_FAST_GATE_PROGRESS] " + json.dumps({"epoch": epoch, "global_step": global_step, "phase": "train"}), flush=True)
        print(
            "[PI05_FAST_GATE_PROGRESS] "
            + json.dumps({"epoch": epoch, "global_step": global_step, "phase": "train_done", "train_s": time.perf_counter() - epoch_t0}),
            flush=True,
        )
        eval_t0 = time.perf_counter()
        if val_records is not None:
            val = evaluate_records(model, val_records, labels, args, device)
        else:
            val = evaluate_loader(model, paths, labels, val_keys, args, device)
        print(
            "[PI05_FAST_GATE_PROGRESS] "
            + json.dumps({"epoch": epoch, "phase": "eval_done", "eval_s": time.perf_counter() - eval_t0, "val_samples": val.get("val_samples", 0)}),
            flush=True,
        )
        summary = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": float(np.mean([r["loss"] for r in rows])),
            "train_gate_loss": float(np.mean([r.get("gate_loss", r["loss"]) for r in rows])),
            "train_rank_loss": float(np.mean([r["rank_loss"] for r in rows])),
            "train_risk_loss": float(np.mean([r.get("risk_loss", 0.0) for r in rows])),
            **val,
            "lr": float(opt.param_groups[0]["lr"]),
            "epoch_s": time.perf_counter() - epoch_t0,
        }
        history.append(summary)
        append_jsonl(log, summary)
        write_json(out / "history.json", {"history": history})
        save_checkpoint(out / "last.pt", model.model, opt, epoch, summary, extra={"args": vars(args), "pi05_state_padding": "7_to_8", "fast_dataloader": True})
        if risk_head is not None:
            save_risk_head(out / "last_risk.pt", risk_head, opt, extra={"args": vars(args), "gate_checkpoint": str(out / "last.pt"), "metrics": summary})
        if summary["overlap_mean"] > best_overlap:
            best_overlap = summary["overlap_mean"]
            save_checkpoint(out / "best.pt", model.model, opt, epoch, summary, extra={"args": vars(args), "pi05_state_padding": "7_to_8", "fast_dataloader": True})
            if risk_head is not None:
                save_risk_head(out / "best_risk.pt", risk_head, opt, extra={"args": vars(args), "gate_checkpoint": str(out / "best.pt"), "metrics": summary})
        print("[PI05_FAST_GATE] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
