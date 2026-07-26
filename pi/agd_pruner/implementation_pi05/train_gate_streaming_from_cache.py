#!/usr/bin/env python3
"""Train PI0.5 Gate with the canonical OpenVLA-OFT ranking objective.

Cache records stay sharded to avoid a 100 GB resident copy.  Apart from the
PI0.5 state padding and invalid third-image slot removal, all Gate/loss/
selection behavior is delegated to ``causal_pruning.common.gate``.
"""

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

import sys

from code_for_analysis.pi05_pruning.gate_aligned import (
    gate_loss,
    make_pi05_gate,
    overlap_at_keep,
    save_checkpoint,
    write_json,
)
from code_for_analysis.pi05_pruning.token_selectors import per_view_topk_valid

ROOT = Path(__file__).resolve().parents[2]
OPENVLA_OFT = ROOT / "openvla-oft"
if str(OPENVLA_OFT) not in sys.path:
    sys.path.insert(0, str(OPENVLA_OFT))

from causal_pruning.common.risk import (  # noqa: E402
    EvidenceRiskConfig,
    RiskHead,
    RiskHeadConfig,
    risk_feature_dict,
    risk_feature_vector,
    save_risk_head,
    selected_view_share,
)


def _install_numpy_pickle_compat() -> None:
    """Allow NumPy-2 pickles to load in older NumPy environments."""

    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)


_install_numpy_pickle_compat()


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
    p.add_argument("--train_risk_head", action="store_true")
    p.add_argument("--risk_weight", type=float, default=0.0)
    p.add_argument("--risk_hidden_dim", type=int, default=64)
    p.add_argument("--risk_dropout", type=float, default=0.05)
    p.add_argument("--risk_active_threshold", type=float, default=0.50)
    p.add_argument("--risk_view_target_weight", type=float, default=1.0)
    p.add_argument("--risk_semantic_target_weight", type=float, default=1.0)
    p.add_argument("--risk_prune_rates", default="0.3,0.5,0.7,0.9")
    return p.parse_args()


def load_labels(path: Path) -> dict[int, torch.Tensor]:
    compact_path = path / "compact_label_map.pt"
    if compact_path.exists():
        obj = torch.load(compact_path, map_location="cpu")
        indices = obj["dataset_indices"].long().tolist()
        scores = obj["scores"].float()
        return {int(idx): scores[i] for i, idx in enumerate(indices)}

    shard_dir = path.parent / "labels_shards"
    shard_files = sorted(shard_dir.glob("labels_shard_*.pkl")) if shard_dir.exists() else []
    rows = []
    if shard_files:
        for shard in shard_files:
            with shard.open("rb") as f:
                for row in pickle.load(f):
                    rows.append(row.get("v3mix", row))
    else:
        with (path / "gradient_labels_all.pkl").open("rb") as f:
            rows = pickle.load(f)

    items = sorted(
        (
            int(row["dataset_index"]),
            np.asarray(row["causal_scores_log1p_sum_norm"], dtype=np.float32),
        )
        for row in rows
    )
    indices = torch.as_tensor([idx for idx, _ in items], dtype=torch.long)
    scores = torch.as_tensor(np.stack([score for _, score in items], axis=0), dtype=torch.float32)
    tmp_path = compact_path.with_suffix(".tmp.pt")
    torch.save({"dataset_indices": indices, "scores": scores}, tmp_path)
    tmp_path.replace(compact_path)
    return {int(idx): scores[i] for i, idx in enumerate(indices.tolist())}


def shard_paths(cache_dir: Path) -> list[Path]:
    index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    return [cache_dir / "shards" / item["file"] for item in index["shards"]]


def key(meta: dict) -> str:
    return f"{meta.get('suite', 'unknown')}:{int(meta.get('episode_index', meta['dataset_index']))}"


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _iou_np(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool).reshape(-1)
    b = np.asarray(b, dtype=bool).reshape(-1)
    union = np.logical_or(a, b).sum()
    if union <= 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / max(1, union))


def scheduler(optimizer, total_steps: int, warmup_ratio: float):
    warmup = int(total_steps * float(warmup_ratio))

    def scale(step: int) -> float:
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        progress = float(step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def stack_records(records, label_map, device):
    first = records[0]
    token = torch.stack([r["token_feat"].float() for r in records]).to(device, non_blocking=True)
    pos = torch.stack([r["pos"].float() for r in records]).to(device, non_blocking=True)
    cam = torch.stack([r["cam_id"].long() for r in records]).to(device, non_blocking=True)
    instr = torch.stack([r["instr_embed"].float() for r in records]).to(device, non_blocking=True)
    state = torch.stack([r["state"].float()[:8] for r in records]).to(device, non_blocking=True)
    teacher = torch.stack([label_map[int(r["meta"]["dataset_index"])] for r in records]).to(device, non_blocking=True)
    valid = torch.stack(
        [torch.as_tensor(r.get("valid_token_mask", r["meta"]["visual_valid_mask"]), dtype=torch.bool) for r in records]
    ).to(device, non_blocking=True)
    return {"token_feat": token, "pos": pos, "cam_id": cam, "instr_embed": instr, "state": state, "teacher": teacher, "valid": valid}


def valid_loss_and_overlap(logits, batch, args):
    # LIBERO PI0.5 has a padded third image slot.  Remove it before calling the
    # unchanged OpenVLA-OFT ranking objective rather than teaching a fake view.
    losses, parts_all = [], []
    overlaps = {keep: [] for keep in (0.9, 0.7, 0.5, 0.3, 0.1)}
    for b in range(logits.shape[0]):
        valid = batch["valid"][b]
        z = logits[b : b + 1, valid]
        y = batch["teacher"][b : b + 1, valid]
        cam = batch["cam_id"][b : b + 1, valid]
        loss, parts = gate_loss(
            z, y, cam,
            dist_weight=args.dist_weight, temperature=args.temperature,
            pairs_per_camera=args.pairs_per_camera, margin=args.rank_margin,
            rank_strategy=args.rank_strategy, keep_ratios=args.keep_ratios,
            keep_weights=args.keep_weights, rank_temperature=args.rank_temperature,
            boundary_width=args.boundary_width, boundary_boost=args.boundary_boost,
            gap_weight=args.gap_weight, rank_scope=args.rank_scope,
        )
        losses.append(loss)
        parts_all.append(parts)
        for keep in overlaps:
            overlaps[keep].append(overlap_at_keep(z, y, cam, keep))
    loss = torch.stack(losses).mean()
    parts = {name: float(np.mean([row[name] for row in parts_all])) for name in parts_all[0]}
    return loss, parts, {f"overlap_keep_{k:.1f}": float(np.mean(v)) for k, v in overlaps.items()}


@torch.no_grad()
def build_risk_supervision(logits, batch, args):
    """Build PI0.5 RiskHead supervision inside the Gate training loop.

    This mirrors the OpenVLA-OFT joint training idea while preserving PI0.5's
    valid-token mask: Gate logits produce the current per-view mask, V3Mix
    causal scores produce the oracle mask, and the RiskHead learns whether
    redundancy/view/semantic safeguards should be active.
    """

    prune_rates = [float(x) for x in str(args.risk_prune_rates).replace(",", " ").split() if x.strip()]
    if not prune_rates:
        return None, None
    risk_cfg = EvidenceRiskConfig(active_threshold=float(args.risk_active_threshold))
    xs, ys = [], []
    logits_cpu = logits.detach().float().cpu()
    teacher_cpu = batch["teacher"].detach().float().cpu()
    token_cpu = batch["token_feat"].detach().float().cpu()
    instr_cpu = batch["instr_embed"].detach().float().cpu()
    cam_cpu = batch["cam_id"].detach().cpu()
    pos_cpu = batch["pos"].detach().cpu()
    valid_cpu = batch["valid"].detach().cpu()
    bsz = int(logits_cpu.shape[0])
    for b in range(bsz):
        valid = valid_cpu[b].numpy().astype(bool).reshape(-1)
        if not valid.any():
            continue
        scores = logits_cpu[b].numpy()
        teacher = teacher_cpu[b].numpy()
        cam_np = cam_cpu[b].numpy()
        pos_np = pos_cpu[b].numpy()
        feat = token_cpu[b]
        instr = instr_cpu[b]
        feat_norm = torch.nn.functional.normalize(feat, dim=-1)
        instr_norm = torch.nn.functional.normalize(instr, dim=-1)
        if instr_norm.dim() == 1:
            semantic_scores = (feat_norm @ instr_norm).numpy()
        else:
            semantic_scores = (feat_norm @ instr_norm.mean(dim=0)).numpy()
        for prune_rate in prune_rates:
            base = per_view_topk_valid(scores, cam_np, float(prune_rate), valid)
            oracle = per_view_topk_valid(teacher, cam_np, float(prune_rate), valid)
            features = risk_feature_dict(
                scores,
                base,
                cam_np,
                pos_np,
                semantic_scores=semantic_scores,
                token_features=feat,
                config=risk_cfg,
            )
            redundancy = float(np.clip(1.0 - _iou_np(base, oracle), 0.0, 1.0))
            view = float(np.clip(abs(selected_view_share(base, cam_np) - selected_view_share(oracle, cam_np)) * 2.0, 0.0, 1.0))
            semantic = float(np.clip(features.get("risk_semantic", 0.0), 0.0, 1.0))
            view *= float(args.risk_view_target_weight)
            semantic *= float(args.risk_semantic_target_weight)
            xs.append(risk_feature_vector(features))
            ys.append(torch.tensor([redundancy, view, semantic], dtype=torch.float32))
    if not xs:
        return None, None
    return torch.stack(xs, dim=0), torch.stack(ys, dim=0)


def joint_loss_for_batch(model, risk_head, batch, args):
    logits = model(batch["token_feat"], batch["pos"], batch["cam_id"], batch["instr_embed"], batch["state"])
    gate_total, parts, overlap = valid_loss_and_overlap(logits, batch, args)
    risk_loss = logits.sum() * 0.0
    if risk_head is not None and bool(args.train_risk_head) and float(args.risk_weight) > 0:
        x, y = build_risk_supervision(logits, batch, args)
        if x is not None:
            x = x.to(device=logits.device, dtype=torch.float32)
            y = y.to(device=logits.device, dtype=torch.float32)
            pred = risk_head(x)
            risk_loss = F.binary_cross_entropy(pred, y)
    total = gate_total + float(args.risk_weight) * risk_loss
    parts = dict(parts)
    parts["loss"] = float(total.detach().cpu())
    parts["gate_loss"] = float(gate_total.detach().cpu())
    parts["risk_loss"] = float(risk_loss.detach().cpu())
    return total, parts, overlap


@torch.no_grad()
def evaluate(model, paths, label_map, val_keys, args, device):
    model.eval()
    losses, metrics, seen = [], {f"overlap_keep_{k:.1f}": [] for k in (0.9, 0.7, 0.5, 0.3, 0.1)}, 0
    for path in paths:
        records = [r for r in torch.load(path, map_location="cpu", weights_only=False)["records"] if key(r["meta"]) in val_keys and int(r["meta"]["dataset_index"]) in label_map]
        for start in range(0, len(records), args.batch_size):
            rows = records[start : start + args.batch_size]
            if not rows:
                continue
            batch = stack_records(rows, label_map, device)
            logits = model(batch["token_feat"], batch["pos"], batch["cam_id"], batch["instr_embed"], batch["state"])
            loss, _, overlap = valid_loss_and_overlap(logits, batch, args)
            losses.append(float(loss.cpu()))
            for name, value in overlap.items():
                metrics[name].append(value)
            seen += len(rows)
            if seen >= args.max_val_samples:
                break
        if seen >= args.max_val_samples:
            break
    out = {"val_loss": float(np.mean(losses)), "val_samples": seen}
    out.update({name: float(np.mean(values)) for name, values in metrics.items()})
    out["overlap_mean"] = float(np.mean([out[name] for name in metrics]))
    model.train()
    return out


def main() -> None:
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "args.json", vars(args))
    log = out / "epoch_metrics.jsonl"; log.write_text("")
    labels = load_labels(Path(args.label_dir))
    paths = shard_paths(Path(args.cache_dir))
    split = json.loads(Path(args.split_manifest).read_text())
    train_keys, val_keys = set(split["train_episode_keys"]), set(split["val_episode_keys"])
    first = torch.load(paths[0], map_location="cpu", weights_only=False)["records"][0]
    model = make_pi05_gate(token_dim=int(first["token_feat"].shape[-1]), hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    risk_head = None
    params = list(model.parameters())
    if args.train_risk_head and float(args.risk_weight) > 0:
        risk_head = RiskHead(RiskHeadConfig(hidden_dim=args.risk_hidden_dim, dropout=args.risk_dropout)).to(device)
        params += list(risk_head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    approx_train = int(split["num_train_samples"])
    steps_per_epoch = int(np.ceil(approx_train / args.batch_size))
    sched = scheduler(opt, steps_per_epoch * args.epochs, args.warmup_ratio)
    init_extra = {"args": vars(args), "pi05_state_padding": "7_to_8", "joint_risk": bool(risk_head is not None)}
    save_checkpoint(out / "init.pt", model.model, opt, 0, {"num_train": approx_train}, extra=init_extra)
    if risk_head is not None:
        save_risk_head(out / "init_risk.pt", risk_head, opt, extra={"args": vars(args), "gate_checkpoint": str(out / "init.pt"), "metrics": {"num_train": approx_train}})
    best_overlap, history, global_step = -1.0, [], 0
    for epoch in range(1, args.epochs + 1):
        epoch_t0 = time.perf_counter(); rows = []
        ordered = list(paths); random.Random(args.seed + epoch).shuffle(ordered)
        pending = []
        for path in ordered:
            shard = torch.load(path, map_location="cpu", weights_only=False)["records"]
            pending.extend(r for r in shard if key(r["meta"]) in train_keys and int(r["meta"]["dataset_index"]) in labels)
            while len(pending) >= args.batch_size:
                records, pending = pending[:args.batch_size], pending[args.batch_size:]
                batch = stack_records(records, labels, device)
                loss, parts, _ = joint_loss_for_batch(model, risk_head, batch, args)
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
                rows.append(parts); global_step += 1
        if pending:
            batch = stack_records(pending, labels, device)
            loss, parts, _ = joint_loss_for_batch(model, risk_head, batch, args)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); rows.append(parts); global_step += 1
        val = evaluate(model, paths, labels, val_keys, args, device)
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
        history.append(summary); append_jsonl(log, summary); write_json(out / "history.json", {"history": history})
        save_checkpoint(out / "last.pt", model.model, opt, epoch, summary, extra={"args": vars(args), "pi05_state_padding": "7_to_8"})
        if risk_head is not None:
            save_risk_head(out / "last_risk.pt", risk_head, opt, extra={"args": vars(args), "gate_checkpoint": str(out / "last.pt"), "metrics": summary})
        if summary["overlap_mean"] > best_overlap:
            best_overlap = summary["overlap_mean"]
            save_checkpoint(out / "best.pt", model.model, opt, epoch, summary, extra={"args": vars(args), "pi05_state_padding": "7_to_8"})
            if risk_head is not None:
                save_risk_head(out / "best_risk.pt", risk_head, opt, extra={"args": vars(args), "gate_checkpoint": str(out / "best.pt"), "metrics": summary})
        print("[PI05_OFT_ALIGNED_GATE] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
