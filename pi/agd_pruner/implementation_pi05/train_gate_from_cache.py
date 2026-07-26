#!/usr/bin/env python3
"""Train GateV1 on PI0.5 feature cache and all-record labels."""

from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from code_for_analysis.gate_v1 import GateMLPV1, GateV1Config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--label_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", default="pi05_gate")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_labels(label_dir: Path):
    with (label_dir / "gradient_labels_all.pkl").open("rb") as f:
        rows = pickle.load(f)
    return {int(r["dataset_index"]): torch.tensor(np.asarray(r["causal_scores_log1p_sum_norm"], dtype=np.float32)) for r in rows}


def load_records(cache_dir: Path, label_map):
    index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    rows = []
    for info in index["shards"]:
        shard = torch.load(cache_dir / "shards" / info["file"], map_location="cpu", weights_only=False)["records"]
        for r in shard:
            idx = int(r["meta"]["dataset_index"])
            if idx in label_map:
                rows.append((r, label_map[idx]))
    if not rows:
        raise RuntimeError("no training rows")
    return rows


def save(path: Path, model, opt, extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "schema_version": "pi05_gate_v1_checkpoint",
        "config": model.config.__dict__,
        "model_state": model.state_dict(),
        "optimizer_state": opt.state_dict(),
        "extra": extra,
    }, path)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.output_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    label_map = load_labels(Path(args.label_dir))
    records = load_records(Path(args.cache_dir), label_map)
    random.shuffle(records)
    split = max(1, int(len(records) * 0.9))
    train, val = records[:split], records[split:] or records[:1]
    token_dim = int(train[0][0]["token_feat"].shape[-1])
    num_cameras = int(max(int(r[0]["cam_id"].max()) for r in records) + 1)
    model = GateMLPV1(GateV1Config(token_dim=token_dim, hidden_dim=args.hidden_dim, dropout=args.dropout, num_cameras=num_cameras)).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    def run_epoch(rows, train_mode: bool):
        model.train(train_mode)
        losses = []
        if train_mode:
            random.shuffle(rows)
        for rec, teacher in rows:
            feat = rec["token_feat"].float().unsqueeze(0).to(args.device)
            pos = rec["pos"].float().unsqueeze(0).to(args.device)
            cam = rec["cam_id"].long().unsqueeze(0).to(args.device)
            instr = rec["instr_embed"].float().unsqueeze(0).to(args.device)
            state = rec["state"].float()[:7].unsqueeze(0).to(args.device)
            y = teacher.float().to(args.device)
            valid = rec.get("valid_token_mask")
            if valid is None:
                valid = rec.get("meta", {}).get("visual_valid_mask")
            valid_t = torch.as_tensor(valid, dtype=torch.bool, device=args.device).reshape(-1) if valid is not None else torch.ones_like(y, dtype=torch.bool)
            logits = model(feat, pos, cam, instr, state)[0]
            logits = logits.masked_fill(~valid_t, -1e9)
            y = y.masked_fill(~valid_t, 0.0)
            y = y / y.sum().clamp_min(1e-8)
            loss = -(y * F.log_softmax(logits, dim=-1)).sum()
            if train_mode:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            losses.append(float(loss.detach().cpu()))
        return float(np.mean(losses)) if losses else 0.0

    best = float("inf")
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(train, True)
        va = run_epoch(val, False)
        row = {"epoch": epoch, "train_loss": tr, "val_loss": va, "elapsed_s": time.time() - t0}
        history.append(row)
        print("[GATE] " + json.dumps(row), flush=True)
        save(out / "last.pt", model, opt, {"args": vars(args), "metrics": row})
        if va < best:
            best = va
            save(out / "best.pt", model, opt, {"args": vars(args), "metrics": row})
    (out / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[GATE_DONE] {out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
