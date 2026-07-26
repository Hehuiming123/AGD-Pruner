#!/usr/bin/env python3
"""Train a single-view CogACT token ranker from feature_cache + labels."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class CogACTSingleViewGate(nn.Module):
    def __init__(self, token_dim: int = 4096, hidden_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.token = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, hidden_dim))
        self.instr = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, hidden_dim))
        self.pos = nn.Linear(2, hidden_dim)
        self.head = nn.Sequential(
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, token_feat, pos, instr_embed):
        x = self.token(token_feat)
        x = x + self.pos(pos)
        x = x + self.instr(instr_embed).unsqueeze(1)
        return self.head(x).squeeze(-1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--label_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", default="cogact_singleview_gate")
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.04)
    p.add_argument("--pairs_per_sample", type=int, default=2048)
    p.add_argument("--rank_margin", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=20260711)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max_val_samples", type=int, default=2048)
    return p.parse_args()


def load_labels(label_dir: Path) -> dict[int, torch.Tensor]:
    compact = label_dir / "compact_label_map.pt"
    if compact.exists():
        obj = torch.load(compact, map_location="cpu")
        return {int(i): obj["scores"][j].float() for j, i in enumerate(obj["dataset_indices"].long().tolist())}
    with (label_dir / "gradient_labels_all.pkl").open("rb") as f:
        rows = pickle.load(f)
    rows = sorted(rows, key=lambda r: int(r["dataset_index"]))
    indices = torch.as_tensor([int(r["dataset_index"]) for r in rows], dtype=torch.long)
    scores = torch.as_tensor(np.stack([np.asarray(r["causal_scores_log1p_sum_norm"], dtype=np.float32) for r in rows]), dtype=torch.float32)
    torch.save({"dataset_indices": indices, "scores": scores}, compact)
    return {int(i): scores[j] for j, i in enumerate(indices.tolist())}


def shard_paths(cache_dir: Path) -> list[Path]:
    idx = json.loads((cache_dir / "index.json").read_text())
    return [cache_dir / "shards" / s["file"] for s in idx["shards"]]


def episode_key(rec: dict) -> str:
    m = rec["meta"]
    return f"{m.get('task_group','unknown')}:{int(m.get('episode_index', m['dataset_index']))}"


def split_keys(paths: list[Path], seed: int, val_fraction: float = 0.1) -> tuple[set[str], set[str], int, int]:
    keys = []
    for p in paths:
        for r in torch.load(p, map_location="cpu", weights_only=False)["records"]:
            keys.append(episode_key(r))
    uniq = sorted(set(keys))
    random.Random(seed).shuffle(uniq)
    n_val = max(1, round(len(uniq) * val_fraction))
    val = set(uniq[:n_val])
    train = set(uniq[n_val:])
    return train, val, sum(k in train for k in keys), sum(k in val for k in keys)


def stack(records: list[dict], label_map: dict[int, torch.Tensor], device):
    token = torch.stack([r["token_feat"].float() for r in records]).to(device)
    pos = torch.stack([r["pos"].float() for r in records]).to(device)
    instr = torch.stack([r["instr_embed"].float() for r in records]).to(device)
    teacher = torch.stack([label_map[int(r["meta"]["dataset_index"])] for r in records]).to(device)
    default_valid = torch.ones(teacher.shape[-1], dtype=torch.bool)
    valid = torch.stack([r.get("valid_token_mask", default_valid).bool() for r in records]).to(device)
    return token, pos, instr, teacher, valid


def pair_loss(pred, teacher, valid, pairs_per_sample: int, margin: float):
    losses = []
    accs = []
    bsz, n = teacher.shape
    for b in range(bsz):
        idx = torch.where(valid[b])[0]
        if idx.numel() < 2:
            continue
        a = idx[torch.randint(0, idx.numel(), (pairs_per_sample,), device=teacher.device)]
        c = idx[torch.randint(0, idx.numel(), (pairs_per_sample,), device=teacher.device)]
        gap = teacher[b, a] - teacher[b, c]
        keep = gap.abs() > 1e-8
        if keep.sum() == 0:
            continue
        sign = gap.sign()
        signed = (pred[b, a] - pred[b, c]) * sign
        losses.append(F.relu(float(margin) - signed[keep]).mean())
        accs.append((signed[keep] > 0).float().mean())
    if not losses:
        return pred.sum() * 0.0, 0.0
    return torch.stack(losses).mean(), float(torch.stack(accs).mean().detach().cpu())


@torch.no_grad()
def evaluate(model, paths, label_map, val_keys, args, device):
    model.eval()
    losses, accs, overlaps, seen = [], [], {k: [] for k in (0.9, 0.7, 0.5, 0.3, 0.1)}, 0
    for p in paths:
        rows = [r for r in torch.load(p, map_location="cpu", weights_only=False)["records"] if episode_key(r) in val_keys and int(r["meta"]["dataset_index"]) in label_map]
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            if not batch:
                continue
            token, pos, instr, teacher, valid = stack(batch, label_map, device)
            pred = model(token, pos, instr)
            loss, acc = pair_loss(pred, teacher, valid, max(128, args.pairs_per_sample // 4), args.rank_margin)
            losses.append(float(loss.cpu()))
            accs.append(acc)
            for keep in overlaps:
                for b in range(pred.shape[0]):
                    idx = torch.where(valid[b])[0]
                    k = max(1, int(round(idx.numel() * keep)))
                    pi = idx[pred[b, idx].topk(k).indices]
                    ti = idx[teacher[b, idx].topk(k).indices]
                    pm = torch.zeros_like(valid[b]).scatter(0, pi, True)
                    tm = torch.zeros_like(valid[b]).scatter(0, ti, True)
                    overlaps[keep].append(float((pm & tm).float().sum().cpu() / k))
            seen += len(batch)
            if seen >= args.max_val_samples:
                break
        if seen >= args.max_val_samples:
            break
    out = {"val_loss": float(np.mean(losses)) if losses else math.nan, "val_pair_acc": float(np.mean(accs)) if accs else math.nan, "val_samples": seen}
    for k, vals in overlaps.items():
        out[f"overlap_keep_{k:.1f}"] = float(np.mean(vals)) if vals else math.nan
    out["overlap_mean"] = float(np.nanmean([out[f"overlap_keep_{k:.1f}"] for k in overlaps]))
    model.train()
    return out


def scheduler(opt, total_steps: int, warmup_ratio: float):
    warmup = int(total_steps * warmup_ratio)
    def scale(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(opt, scale)


def main() -> None:
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    label_map = load_labels(Path(args.label_dir))
    paths = shard_paths(Path(args.cache_dir))
    train_keys, val_keys, n_train, n_val = split_keys(paths, args.seed)
    first = torch.load(paths[0], map_location="cpu", weights_only=False)["records"][0]
    model = CogACTSingleViewGate(token_dim=int(first["token_feat"].shape[-1]), hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = scheduler(opt, int(np.ceil(n_train / args.batch_size)) * args.epochs, args.warmup_ratio)
    best = -1.0
    history = []
    step = 0
    for epoch in range(1, args.epochs + 1):
        rows = []
        ordered = list(paths); random.Random(args.seed + epoch).shuffle(ordered)
        pending = []
        t0 = time.time()
        for p in ordered:
            shard = torch.load(p, map_location="cpu", weights_only=False)["records"]
            pending.extend(r for r in shard if episode_key(r) in train_keys and int(r["meta"]["dataset_index"]) in label_map)
            while len(pending) >= args.batch_size:
                batch, pending = pending[:args.batch_size], pending[args.batch_size:]
                token, pos, instr, teacher, valid = stack(batch, label_map, device)
                pred = model(token, pos, instr)
                loss, acc = pair_loss(pred, teacher, valid, args.pairs_per_sample, args.rank_margin)
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
                rows.append({"loss": float(loss.detach().cpu()), "pair_acc": acc}); step += 1
        if pending:
            token, pos, instr, teacher, valid = stack(pending, label_map, device)
            pred = model(token, pos, instr)
            loss, acc = pair_loss(pred, teacher, valid, args.pairs_per_sample, args.rank_margin)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            rows.append({"loss": float(loss.detach().cpu()), "pair_acc": acc}); step += 1
        val = evaluate(model, paths, label_map, val_keys, args, device)
        row = {"epoch": epoch, "global_step": step, "train_loss": float(np.mean([r["loss"] for r in rows])), "train_pair_acc": float(np.mean([r["pair_acc"] for r in rows])), "epoch_s": time.time() - t0, **val}
        history.append(row)
        with (out / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        torch.save({"model_state_dict": model.state_dict(), "args": vars(args), "metrics": row}, out / "last.pt")
        if row["overlap_mean"] > best:
            best = row["overlap_mean"]
            torch.save({"model_state_dict": model.state_dict(), "args": vars(args), "metrics": row}, out / "best.pt")
        print("[COGACT_GATE] " + json.dumps(row), flush=True)
    (out / "summary.json").write_text(json.dumps({"best_overlap_mean": best, "history": history}, indent=2) + "\n")


if __name__ == "__main__":
    main()
