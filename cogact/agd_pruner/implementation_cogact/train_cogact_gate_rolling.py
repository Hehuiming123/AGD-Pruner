#!/usr/bin/env python3
"""Rolling-buffer CogACT Gate training from live label shards.

This is a producer/consumer-friendly alternative to the two-stage pipeline:

1. label workers keep writing ``labels_shard_*.pkl`` files;
2. this trainer polls the directory, consumes newly finished shards, and keeps
   only a small rolling buffer in CPU RAM;
3. every expensive gradient-label sample is reused for a few rank-loss updates,
   without waiting for the full label cache to finish or loading all shards.

The model, target labels, and pairwise rank loss intentionally match
``train_cogact_gate_rank_only.py`` so the optimization target stays unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from train_cogact_gate_rank_only import (
    CogACTGate,
    load_records,
    pairwise_rank_loss,
    to_batch,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--target_key", default="v3mix", choices=["v1", "v2", "v3mix"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--pairs_per_sample", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--min_gap", type=float, default=1e-4)
    p.add_argument("--buffer_size", type=int, default=384)
    p.add_argument("--val_buffer_size", type=int, default=128)
    p.add_argument("--val_fraction", type=float, default=0.08)
    p.add_argument("--updates_per_shard", type=int, default=24)
    p.add_argument("--poll_seconds", type=float, default=20.0)
    p.add_argument("--eval_every_updates", type=int, default=100)
    p.add_argument("--save_every_updates", type=int, default=200)
    p.add_argument("--expected_workers", type=int, default=4)
    p.add_argument("--stop_when_done", action="store_true")
    p.add_argument("--max_shards", type=int, default=0)
    p.add_argument("--max_records", type=int, default=0)
    p.add_argument("--max_runtime_seconds", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=20260704)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--delete_processed_shards",
        action="store_true",
        help="Delete shard files after they are consumed. Disabled by default for safety.",
    )
    return p.parse_args()


def find_live_shards(label_dir: Path) -> list[Path]:
    direct = list(label_dir.glob("labels_shard_*.pkl"))
    worker = list(label_dir.glob("worker_*/labels_shard_*.pkl"))
    return sorted(set(direct + worker), key=lambda p: str(p))


def all_workers_done(label_dir: Path, expected_workers: int) -> bool:
    if (label_dir / "DONE").exists():
        return True
    summaries = list(label_dir.glob("worker_*/summary.json"))
    return expected_workers > 0 and len(summaries) >= expected_workers


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sample_batch(buf: deque[dict], batch_size: int, rng: random.Random) -> list[dict]:
    items = list(buf)
    if len(items) <= batch_size:
        return items
    return rng.sample(items, batch_size)


@torch.no_grad()
def evaluate_buffer(
    model: torch.nn.Module,
    val_buffer: deque[dict],
    *,
    target_key: str,
    device: torch.device,
    batch_size: int,
    pairs_per_sample: int,
    temperature: float,
    min_gap: float,
) -> dict[str, float]:
    if not val_buffer:
        return {
            "loss": math.nan,
            "pair_acc": math.nan,
            "num_eval": 0.0,
            "top10_overlap": math.nan,
            "top30_overlap": math.nan,
            "top50_overlap": math.nan,
            "top70_overlap": math.nan,
            "overlap_mean": math.nan,
        }
    model.eval()
    records = list(val_buffer)
    losses: list[float] = []
    accs: list[float] = []
    overlaps: dict[str, list[float]] = {f"top{k}": [] for k in (10, 30, 50, 70)}
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        x, y = to_batch(chunk, target_key, device)
        pred = model(x)
        loss, acc = pairwise_rank_loss(
            pred,
            y,
            pairs_per_sample=max(128, pairs_per_sample // 2),
            temperature=temperature,
            min_gap=min_gap,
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
    metrics = {
        "loss": float(np.mean(losses)) if losses else math.nan,
        "pair_acc": float(np.mean(accs)) if accs else math.nan,
        "num_eval": float(len(records)),
    }
    for key, vals in overlaps.items():
        metrics[f"{key}_overlap"] = float(np.mean(vals)) if vals else math.nan
    metrics["overlap_mean"] = float(
        np.mean([metrics[f"top{k}_overlap"] for k in (10, 30, 50, 70)])
    )
    return metrics


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"processed_shards": [], "processed_records": 0, "updates": 0, "best_overlap_mean": -1.0}


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    label_dir = Path(args.label_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.jsonl"
    state_path = out / "state.json"

    state = load_state(state_path) if args.resume else {
        "processed_shards": [],
        "processed_records": 0,
        "updates": 0,
        "best_overlap_mean": -1.0,
    }
    processed = set(state.get("processed_shards", []))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = CogACTGate(hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    latest = out / "latest_gate.pt"
    if args.resume and latest.exists():
        ckpt = torch.load(latest, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            opt.load_state_dict(ckpt["optimizer_state_dict"])

    train_buffer: deque[dict] = deque(maxlen=args.buffer_size)
    val_buffer: deque[dict] = deque(maxlen=args.val_buffer_size)
    best_overlap = float(state.get("best_overlap_mean", -1.0))
    updates = int(state.get("updates", 0))
    processed_records = int(state.get("processed_records", 0))
    t0 = time.time()
    save_json(out / "config.json", vars(args))
    print("[start] " + json.dumps(vars(args), ensure_ascii=False), flush=True)

    def save_checkpoint(name: str, metrics: dict | None = None) -> None:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "config": vars(args),
                "updates": updates,
                "processed_records": processed_records,
                "metrics": metrics or {},
            },
            out / name,
        )

    while True:
        elapsed = time.time() - t0
        if args.max_runtime_seconds > 0 and elapsed >= args.max_runtime_seconds:
            break
        shards = [p for p in find_live_shards(label_dir) if str(p) not in processed]
        if args.max_shards > 0:
            remaining = max(0, args.max_shards - len(processed))
            shards = shards[:remaining]
        if not shards:
            done = all_workers_done(label_dir, args.expected_workers)
            if args.stop_when_done and done:
                break
            time.sleep(args.poll_seconds)
            continue

        for shard in shards:
            if args.max_runtime_seconds > 0 and time.time() - t0 >= args.max_runtime_seconds:
                break
            if args.max_records > 0 and processed_records >= args.max_records:
                break
            try:
                records = load_records(shard)
            except Exception as exc:
                row = {"type": "load_error", "path": str(shard), "error": repr(exc), "elapsed_s": time.time() - t0}
                append_jsonl(metrics_path, row)
                print("[load_error] " + json.dumps(row, ensure_ascii=False), flush=True)
                time.sleep(args.poll_seconds)
                continue
            rng.shuffle(records)
            if args.max_records > 0:
                records = records[: max(0, args.max_records - processed_records)]
            for rec in records:
                if rng.random() < args.val_fraction:
                    val_buffer.append(rec)
                else:
                    train_buffer.append(rec)
            processed.add(str(shard))
            processed_records += len(records)

            shard_losses: list[float] = []
            shard_accs: list[float] = []
            for _ in range(args.updates_per_shard):
                if len(train_buffer) < max(2, args.batch_size):
                    break
                batch = sample_batch(train_buffer, args.batch_size, rng)
                model.train()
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
                updates += 1
                shard_losses.append(float(loss.item()))
                shard_accs.append(float(acc))

                if args.eval_every_updates > 0 and updates % args.eval_every_updates == 0:
                    metrics = evaluate_buffer(
                        model,
                        val_buffer,
                        target_key=args.target_key,
                        device=device,
                        batch_size=args.batch_size,
                        pairs_per_sample=args.pairs_per_sample,
                        temperature=args.temperature,
                        min_gap=args.min_gap,
                    )
                    row = {
                        "type": "eval",
                        "updates": updates,
                        "processed_shards": len(processed),
                        "processed_records": processed_records,
                        "train_buffer": len(train_buffer),
                        "val_buffer": len(val_buffer),
                        "elapsed_s": time.time() - t0,
                        **{f"val_{k}": v for k, v in metrics.items()},
                    }
                    append_jsonl(metrics_path, row)
                    print("[eval] " + json.dumps(row, ensure_ascii=False), flush=True)
                    if not math.isnan(metrics["overlap_mean"]) and metrics["overlap_mean"] > best_overlap:
                        best_overlap = float(metrics["overlap_mean"])
                        save_checkpoint("best_gate.pt", metrics)

                if args.save_every_updates > 0 and updates % args.save_every_updates == 0:
                    save_checkpoint("latest_gate.pt")

            row = {
                "type": "shard",
                "path": str(shard),
                "updates": updates,
                "processed_shards": len(processed),
                "processed_records": processed_records,
                "train_buffer": len(train_buffer),
                "val_buffer": len(val_buffer),
                "shard_train_loss": float(np.mean(shard_losses)) if shard_losses else math.nan,
                "shard_pair_acc": float(np.mean(shard_accs)) if shard_accs else math.nan,
                "elapsed_s": time.time() - t0,
            }
            append_jsonl(metrics_path, row)
            print("[shard] " + json.dumps(row, ensure_ascii=False), flush=True)

            state = {
                "processed_shards": sorted(processed),
                "processed_records": processed_records,
                "updates": updates,
                "best_overlap_mean": best_overlap,
                "elapsed_s": time.time() - t0,
            }
            save_json(state_path, state)
            if args.delete_processed_shards:
                shard.unlink(missing_ok=True)

        if args.max_shards > 0 and len(processed) >= args.max_shards:
            break
        if args.max_records > 0 and processed_records >= args.max_records:
            break

    final_metrics = evaluate_buffer(
        model,
        val_buffer,
        target_key=args.target_key,
        device=device,
        batch_size=args.batch_size,
        pairs_per_sample=args.pairs_per_sample,
        temperature=args.temperature,
        min_gap=args.min_gap,
    )
    if not math.isnan(final_metrics["overlap_mean"]) and final_metrics["overlap_mean"] > best_overlap:
        best_overlap = float(final_metrics["overlap_mean"])
        save_checkpoint("best_gate.pt", final_metrics)
    save_checkpoint("latest_gate.pt", final_metrics)
    summary = {
        "best_overlap_mean": best_overlap,
        "updates": updates,
        "processed_shards": len(processed),
        "processed_records": processed_records,
        "train_buffer": len(train_buffer),
        "val_buffer": len(val_buffer),
        "elapsed_s": time.time() - t0,
        **{f"final_{k}": v for k, v in final_metrics.items()},
        "best_checkpoint": str(out / "best_gate.pt"),
        "latest_checkpoint": str(out / "latest_gate.pt"),
    }
    save_json(out / "summary.json", summary)
    print("[done] " + json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
