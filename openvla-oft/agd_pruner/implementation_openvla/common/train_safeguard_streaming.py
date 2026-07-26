#!/usr/bin/env python3
"""Train the OpenVLA-OFT safeguard controller with a frozen Gate."""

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
sys.path.insert(0, str(ROOT))

from causal_pruning.common.gate import load_checkpoint, write_json
from causal_pruning.common.safeguard import (
    SafeguardHead,
    SafeguardHeadConfig,
    build_safeguard_supervision,
    safeguard_loss,
    save_safeguard_head,
)
from causal_pruning.common.train_gate_streaming import (
    append_jsonl,
    install_runtime_debug,
    load_index,
    load_shard_file,
    make_batch,
    make_scheduler,
    select_indices,
    shard_path,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--gate_checkpoint", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20260515)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.04)
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--keep_ratios", type=str, default="0.9,0.7,0.5,0.3,0.1")
    p.add_argument("--use_fixed_keep_ratios", action="store_true")
    p.add_argument("--random_keep_count", type=int, default=1)
    p.add_argument("--random_keep_min", type=float, default=0.10)
    p.add_argument("--random_keep_max", type=float, default=0.70)
    p.add_argument("--base_policy", choices=["per_camera", "view_adaptive", "per_view_adaptive", "global_topk"], default="per_view_adaptive")
    p.add_argument("--min_budget_share", type=float, default=0.40)
    p.add_argument("--max_budget_share", type=float, default=0.60)
    p.add_argument("--max_repair_ratio", type=float, default=0.18)
    p.add_argument("--view_weight", type=float, default=1.0)
    p.add_argument("--repair_weight", type=float, default=1.0)
    p.add_argument("--diversity_weight", type=float, default=0.7)
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_val_samples", type=int, default=4096)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--save_every_epoch", action="store_true")
    p.add_argument(
        "--torch_load_mmap",
        action="store_true",
        help="Use torch.load(..., mmap=True) when streaming large feature-cache shards.",
    )
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def supervision_for_batch(gate, batch, args, seed: int):
    with torch.no_grad():
        logits = gate(batch["token_feat"], batch["pos"], batch["cam_id"], batch["instr_embed"], batch["state"])
    return build_safeguard_supervision(
        logits,
        batch,
        keep_ratios=args.keep_ratios,
        use_fixed_keep_ratios=bool(args.use_fixed_keep_ratios),
        random_keep_count=int(args.random_keep_count),
        random_keep_min=float(args.random_keep_min),
        random_keep_max=float(args.random_keep_max),
        base_policy=str(args.base_policy),
        min_budget_share=float(args.min_budget_share),
        max_budget_share=float(args.max_budget_share),
        max_repair_ratio=float(args.max_repair_ratio),
        seed=int(seed),
    )


@torch.no_grad()
def evaluate(gate, head, index, args, device):
    head.eval()
    losses = []
    rows = 0
    seen = 0
    for info in index["shards"]:
        shard = load_shard_file(shard_path(args.cache_dir, info), args)
        idxs = select_indices(shard["meta"], args, train=False)
        for start in range(0, len(idxs), args.batch_size):
            if args.max_val_samples is not None and seen >= args.max_val_samples:
                break
            sub = idxs[start : start + args.batch_size]
            if args.max_val_samples is not None:
                sub = sub[: max(0, args.max_val_samples - seen)]
            batch = make_batch(shard, sub, device)
            x, y = supervision_for_batch(gate, batch, args, seed=args.seed + seen)
            if x.shape[0] <= 0:
                seen += len(sub)
                continue
            pred = head(x.to(device=device, dtype=torch.float32))
            loss = safeguard_loss(
                pred,
                y.to(device=device, dtype=torch.float32),
                view_weight=float(args.view_weight),
                repair_weight=float(args.repair_weight),
                diversity_weight=float(args.diversity_weight),
            )
            losses.append(float(loss.detach().cpu()))
            rows += int(x.shape[0])
            seen += len(sub)
        del shard
        if args.max_val_samples is not None and seen >= args.max_val_samples:
            break
    head.train()
    return {
        "val_loss": float(np.mean(losses)) if losses else float("nan"),
        "val_samples": int(seen),
        "val_safeguard_rows": int(rows),
    }


def main():
    args = parse_args()
    thread_cap = int(os.environ.get("GATE_TORCH_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "8")))
    if thread_cap > 0:
        torch.set_num_threads(thread_cap)
        try:
            torch.set_num_interop_threads(max(1, min(4, thread_cap)))
        except RuntimeError:
            pass
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.output_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    install_runtime_debug(out_dir)
    write_json(out_dir / "args.json", vars(args))
    metrics_path = out_dir / "train_metrics.jsonl"
    epoch_metrics_path = out_dir / "epoch_metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    epoch_metrics_path.write_text("", encoding="utf-8")

    index = load_index(args.cache_dir)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    gate, gate_ckpt = load_checkpoint(args.gate_checkpoint, device=device)
    gate.eval()
    for p in gate.parameters():
        p.requires_grad_(False)
    head = SafeguardHead(SafeguardHeadConfig(hidden_dim=args.hidden_dim, dropout=args.dropout)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    num_records = int(index.get("num_records", sum(s.get("num_samples", 0) for s in index["shards"])))
    approx_train = int(num_records * (1.0 - args.val_fraction))
    if args.max_train_samples is not None:
        approx_train = min(approx_train, args.max_train_samples)
    steps_per_epoch = max(1, int(np.ceil(approx_train / max(1, args.batch_size))))
    scheduler = make_scheduler(opt, steps_per_epoch * max(1, args.epochs), args.warmup_ratio)
    save_safeguard_head(out_dir / "init_safeguard.pt", head, opt, extra={"args": vars(args), "gate_checkpoint": args.gate_checkpoint})

    print("[safeguard_config] " + json.dumps(vars(args), ensure_ascii=False, indent=2), flush=True)
    print("[safeguard_train_start] " + json.dumps({"num_records": num_records, "steps_per_epoch_est": steps_per_epoch}, ensure_ascii=False), flush=True)

    best_val = float("inf")
    global_step = 0
    history = []
    shard_infos = list(index["shards"])
    for epoch in range(1, args.epochs + 1):
        head.train()
        rng = random.Random(args.seed + epoch)
        rng.shuffle(shard_infos)
        losses = []
        rows_seen = 0
        train_seen = 0
        t_epoch = time.perf_counter()
        for info in shard_infos:
            shard = load_shard_file(shard_path(args.cache_dir, info), args)
            idxs = select_indices(shard["meta"], args, train=True)
            rng.shuffle(idxs)
            for start in range(0, len(idxs), args.batch_size):
                if args.max_train_samples is not None and train_seen >= args.max_train_samples:
                    break
                sub = idxs[start : start + args.batch_size]
                if args.max_train_samples is not None:
                    sub = sub[: max(0, args.max_train_samples - train_seen)]
                t0 = time.perf_counter()
                batch = make_batch(shard, sub, device)
                x, y = supervision_for_batch(gate, batch, args, seed=args.seed + epoch * 1000003 + global_step)
                if x.shape[0] <= 0:
                    train_seen += len(sub)
                    continue
                pred = head(x.to(device=device, dtype=torch.float32))
                loss = safeguard_loss(
                    pred,
                    y.to(device=device, dtype=torch.float32),
                    view_weight=float(args.view_weight),
                    repair_weight=float(args.repair_weight),
                    diversity_weight=float(args.diversity_weight),
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                scheduler.step()
                global_step += 1
                train_seen += len(sub)
                rows_seen += int(x.shape[0])
                losses.append(float(loss.detach().cpu()))
                if global_step % max(1, args.log_every) == 0 or global_step == 1:
                    row = {
                        "type": "train_step",
                        "epoch": epoch,
                        "global_step": global_step,
                        "loss": float(loss.detach().cpu()),
                        "lr": float(opt.param_groups[0]["lr"]),
                        "batch_size": len(sub),
                        "safeguard_rows": int(x.shape[0]),
                        "step_s": time.perf_counter() - t0,
                        "time_unix": time.time(),
                    }
                    append_jsonl(metrics_path, row)
                    print("[safeguard_train_step] " + json.dumps(row, ensure_ascii=False), flush=True)
                if args.dry_run:
                    break
            del shard
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if args.dry_run or (args.max_train_samples is not None and train_seen >= args.max_train_samples):
                break
        val = evaluate(gate, head, index, args, device)
        epoch_metrics = {
            "epoch": epoch,
            "global_step": global_step,
            "train_samples": int(train_seen),
            "train_safeguard_rows": int(rows_seen),
            "train_loss": float(np.mean(losses)) if losses else float("nan"),
            **val,
            "lr": float(opt.param_groups[0]["lr"]),
            "epoch_s": time.perf_counter() - t_epoch,
            "time_unix": time.time(),
        }
        history.append(epoch_metrics)
        write_json(out_dir / "history.json", {"history": history})
        append_jsonl(epoch_metrics_path, {"type": "epoch", **epoch_metrics})
        save_safeguard_head(out_dir / "last_safeguard.pt", head, opt, extra={"args": vars(args), "gate_checkpoint": args.gate_checkpoint, "metrics": epoch_metrics, "gate_extra": gate_ckpt.get("extra", {})})
        if args.save_every_epoch:
            save_safeguard_head(out_dir / f"epoch_{epoch:03d}_safeguard.pt", head, opt, extra={"args": vars(args), "gate_checkpoint": args.gate_checkpoint, "metrics": epoch_metrics})
        if float(val["val_loss"]) < best_val:
            best_val = float(val["val_loss"])
            save_safeguard_head(out_dir / "best_safeguard.pt", head, opt, extra={"args": vars(args), "gate_checkpoint": args.gate_checkpoint, "metrics": epoch_metrics})
        print("[safeguard_epoch] " + json.dumps(epoch_metrics, ensure_ascii=False), flush=True)
        if args.dry_run:
            break
    print(f"[safeguard_done] checkpoints in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
