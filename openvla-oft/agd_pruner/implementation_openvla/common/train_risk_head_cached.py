#!/usr/bin/env python3
"""Train a tiny RiskHead from cached Gate features and subset teachers.

This trainer is intentionally lightweight.  It does not retrain the Gate and
does not run OpenVLA.  It consumes an existing feature cache that already has:

  token_feat, pos, cam_id, instr_embed, state, subset_teacher

and a trained Gate checkpoint.  For each sample and keep ratio, it compares
the current Gate top-k mask with the redundancy-aware subset teacher mask and
trains RiskHead to predict whether safeguards are useful.

中文说明：
RiskHead 学的不是 token 分数，而是“当前 causal top-k 有没有结构风险”。
因此输入只是若干统计量：空间集中、视角偏置、semantic IoU、top-k margin 等。
当前版本没有重新计算语义分数，所以 semantic target 默认为 0；后续可以接入
semantic oracle improvement 标签。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from causal_pruning.common.gate import load_checkpoint
from causal_pruning.common.masks import topk_mask
from causal_pruning.common.risk import (
    EvidenceRiskConfig,
    RiskHead,
    RiskHeadConfig,
    risk_feature_dict,
    risk_feature_vector,
    save_risk_head,
    selected_view_share,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--gate_checkpoint", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--keep_ratios", nargs="+", type=float, default=None)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--hidden_dim", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--val_fraction", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cuda")
    p.add_argument("--risk_active_threshold", type=float, default=0.50)
    p.add_argument(
        "--risk_view_target_weight",
        type=float,
        default=1.0,
        help=(
            "Weight for the view-allocation target. Set to 0 when view budget "
            "is handled by gate_view causal-mass allocation and RiskHead should "
            "only learn intra-view redundancy/semantic risk."
        ),
    )
    p.add_argument(
        "--risk_semantic_target_weight",
        type=float,
        default=1.0,
        help="Weight for semantic-risk target. Current cached trainer uses a zero semantic target unless extended.",
    )
    return p.parse_args()


def shard_paths(cache_dir: Path):
    d = cache_dir / "shards"
    if d.exists():
        return sorted(d.glob("*.pt"))
    return sorted(cache_dir.glob("*.pt"))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    u = np.logical_or(a, b).sum()
    if u == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / u)


@torch.no_grad()
def build_training_rows(args, gate):
    rows_x, rows_y = [], []
    cache_dir = Path(args.cache_dir)
    paths = shard_paths(cache_dir)
    rng = random.Random(args.seed)
    risk_cfg = EvidenceRiskConfig(active_threshold=float(args.risk_active_threshold))
    seen = 0
    for path in tqdm(paths, desc="risk cache"):
        shard = torch.load(path, map_location="cpu", weights_only=False)
        if "subset_teacher" not in shard:
            continue
        keep_ratios = shard.get("subset_keep_ratios")
        if keep_ratios is not None:
            keep_ratios = [float(x) for x in keep_ratios.cpu().tolist()]
        else:
            keep_ratios = args.keep_ratios or [0.7, 0.5, 0.3, 0.1]
        if args.keep_ratios is not None:
            # Keep only requested ratios if present in the cache.
            req = [float(x) for x in args.keep_ratios]
            keep_indices = [i for i, k in enumerate(keep_ratios) if any(abs(k - r) < 1e-6 for r in req)]
        else:
            keep_indices = list(range(len(keep_ratios)))
        if not keep_indices:
            continue

        n = int(shard["token_feat"].shape[0])
        order = list(range(n))
        rng.shuffle(order)
        for start in range(0, n, args.batch_size):
            idx = order[start : start + args.batch_size]
            token = shard["token_feat"][idx].to(args.device, dtype=torch.float16 if args.device.startswith("cuda") else torch.float32)
            pos = shard["pos"][idx].to(args.device)
            cam = shard["cam_id"][idx].to(args.device)
            instr = shard["instr_embed"][idx].to(args.device, dtype=token.dtype)
            state = shard["state"][idx].to(args.device)
            logits = gate(token, pos, cam, instr, state).detach().float().cpu()
            token_cpu = token.detach().float().cpu()
            for bi, sample_idx in enumerate(idx):
                scores = logits[bi].numpy()
                cam_np = shard["cam_id"][sample_idx].cpu().numpy()
                pos_np = shard["pos"][sample_idx].cpu().numpy()
                feat = token_cpu[bi]
                instr = torch.nn.functional.normalize(shard["instr_embed"][sample_idx].float().cpu(), dim=-1)
                feat_norm = torch.nn.functional.normalize(feat, dim=-1)
                semantic_scores = (feat_norm @ instr).numpy()
                for ki in keep_indices:
                    keep = keep_ratios[ki]
                    base = topk_mask(scores, keep, cam_np, per_camera=True)
                    subset = shard["subset_teacher"][sample_idx, ki].float().cpu().numpy() > 0.5
                    features = risk_feature_dict(
                        scores,
                        base,
                        cam_np,
                        pos_np,
                        semantic_scores=semantic_scores,
                        token_features=feat,
                        config=risk_cfg,
                    )
                    x = risk_feature_vector(features).numpy()
                    # Redundancy target: high when subset teacher meaningfully
                    # replaces causal top-k with a non-redundant set.
                    red = float(np.clip(1.0 - iou(base, subset), 0.0, 1.0))
                    # View target: high when subset teacher changes dominant-view
                    # share.  Existing ACSD subset teachers are often per-camera,
                    # so this usually stays small, as desired.
                    view = float(np.clip(abs(selected_view_share(base, cam_np) - selected_view_share(subset, cam_np)) * 2.0, 0.0, 1.0))
                    sem = float(np.clip(features.get("risk_semantic", 0.0), 0.0, 1.0))
                    view *= float(args.risk_view_target_weight)
                    sem *= float(args.risk_semantic_target_weight)
                    rows_x.append(x)
                    rows_y.append(np.asarray([red, view, sem], dtype=np.float32))
                    seen += 1
                    if args.max_samples is not None and seen >= args.max_samples:
                        return np.asarray(rows_x, dtype=np.float32), np.asarray(rows_y, dtype=np.float32)
    return np.asarray(rows_x, dtype=np.float32), np.asarray(rows_y, dtype=np.float32)


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    gate, gate_ckpt = load_checkpoint(args.gate_checkpoint, device=args.device)
    gate.eval()
    x, y = build_training_rows(args, gate)
    if x.shape[0] == 0:
        raise RuntimeError("No RiskHead training rows were built. Does the cache contain subset_teacher?")
    n = x.shape[0]
    perm = np.random.permutation(n)
    n_val = max(1, int(round(n * float(args.val_fraction))))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    xt = torch.tensor(x, dtype=torch.float32, device=args.device)
    yt = torch.tensor(y, dtype=torch.float32, device=args.device)

    model = RiskHead(RiskHeadConfig(hidden_dim=args.hidden_dim, dropout=args.dropout)).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    metrics = []
    best_val = float("inf")
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_perm = train_idx.copy()
        np.random.shuffle(train_perm)
        losses = []
        for start in range(0, len(train_perm), args.batch_size):
            idx = torch.tensor(train_perm[start : start + args.batch_size], dtype=torch.long, device=args.device)
            pred = model(xt[idx])
            loss = F.binary_cross_entropy(pred, yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            pred = model(xt[torch.tensor(val_idx, dtype=torch.long, device=args.device)])
            val_loss = float(F.binary_cross_entropy(pred, yt[torch.tensor(val_idx, dtype=torch.long, device=args.device)]).cpu())
            mae = float(torch.mean(torch.abs(pred - yt[torch.tensor(val_idx, dtype=torch.long, device=args.device)])).cpu())
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss, "val_mae": mae}
        metrics.append(row)
        print("[risk_epoch] " + json.dumps(row, ensure_ascii=False), flush=True)
        save_risk_head(out_dir / "last.pt", model, opt, extra={"args": vars(args), "gate_checkpoint": args.gate_checkpoint, "metrics": row})
        if val_loss < best_val:
            best_val = val_loss
            best = row
            save_risk_head(out_dir / "best.pt", model, opt, extra={"args": vars(args), "gate_checkpoint": args.gate_checkpoint, "metrics": row})
    (out_dir / "history.json").write_text(json.dumps({"args": vars(args), "num_rows": int(n), "best": best, "metrics": metrics}, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
