#!/usr/bin/env python3
"""Low-RAM Gate training from sharded OpenVLA-OFT feature cache.

The normal cached trainer concatenates all shards into CPU RAM, which is fine
for StarVLA-sized features but too large for OpenVLA-OFT (512 visual tokens).
This trainer streams one shard at a time and keeps the checkpoint format
identical to `train_gate_cached.py`.
"""

from __future__ import annotations

import argparse
import atexit
import faulthandler
import hashlib
import json
import os
import random
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.gate import GateConfig, GateMLP, gate_loss, overlap_at_keep, save_checkpoint, write_json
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
from causal_pruning.common.safeguard import (
    SafeguardHead,
    SafeguardHeadConfig,
    build_safeguard_supervision,
    safeguard_loss,
    save_safeguard_head,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20260515)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=256)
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
    p.add_argument("--train_risk_head", action="store_true")
    p.add_argument("--risk_weight", type=float, default=0.0)
    p.add_argument("--risk_hidden_dim", type=int, default=64)
    p.add_argument("--risk_dropout", type=float, default=0.05)
    p.add_argument("--risk_active_threshold", type=float, default=0.50)
    p.add_argument(
        "--risk_view_target_weight",
        type=float,
        default=1.0,
        help=(
            "Weight for RiskHead view-allocation target. Set to 0 when "
            "gate_view handles cross-view budget and RiskHead should only "
            "learn intra-view safeguards."
        ),
    )
    p.add_argument(
        "--risk_semantic_target_weight",
        type=float,
        default=1.0,
        help="Weight for RiskHead semantic-risk target.",
    )
    p.add_argument("--train_safeguard_head", action="store_true")
    p.add_argument("--safeguard_weight", type=float, default=0.0)
    p.add_argument("--safeguard_hidden_dim", type=int, default=64)
    p.add_argument("--safeguard_dropout", type=float, default=0.05)
    p.add_argument(
        "--safeguard_base_policy",
        choices=["per_camera", "view_adaptive", "per_view_adaptive", "global_topk"],
        default="per_view_adaptive",
    )
    p.add_argument("--safeguard_use_fixed_keep_ratios", action="store_true")
    p.add_argument("--safeguard_min_budget_share", type=float, default=0.40)
    p.add_argument("--safeguard_max_budget_share", type=float, default=0.60)
    p.add_argument("--safeguard_random_keep_count", type=int, default=1)
    p.add_argument("--safeguard_random_keep_min", type=float, default=0.10)
    p.add_argument("--safeguard_random_keep_max", type=float, default=0.70)
    p.add_argument("--safeguard_max_repair_ratio", type=float, default=0.18)
    p.add_argument("--safeguard_view_weight", type=float, default=1.0)
    p.add_argument("--safeguard_repair_weight", type=float, default=1.0)
    p.add_argument("--safeguard_diversity_weight", type=float, default=0.7)
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_val_samples", type=int, default=2048)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--save_every_epoch", action="store_true")
    p.add_argument(
        "--torch_load_mmap",
        action="store_true",
        help=(
            "Use torch.load(..., mmap=True) for large shard files. This keeps "
            "training numerically identical but can reduce CPU memory copy and "
            "page-cache pressure when streaming multi-GB feature shards."
        ),
    )
    p.add_argument(
        "--resume_checkpoint",
        default=None,
        help=(
            "Resume from an existing Gate checkpoint. Existing metrics/history "
            "are preserved and training continues from checkpoint epoch + 1."
        ),
    )
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def append_jsonl(path: Path, row: Dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def log_event(path: Path, event: str, **payload) -> None:
    row = {"type": event, "time_unix": time.time(), **payload}
    append_jsonl(path, row)
    print(f"[{event}] " + json.dumps(row, ensure_ascii=False), flush=True)


def install_runtime_debug(out_dir: Path) -> None:
    """Install crash/signal breadcrumbs for long nohup training jobs.

    中文说明：
    之前后台训练偶尔只打印到第一步就静默退出，日志里没有 traceback。
    这里打开 faulthandler，并把 SIGTERM/SIGHUP/SIGINT/正常退出都写入
    runtime_events.jsonl。这样如果进程被外部杀掉、shell 断开、或者 Python
    异常退出，我们至少能知道是哪一种，而不是只看到训练停在某一步。
    """

    event_path = out_dir / "runtime_events.jsonl"
    event_path.write_text("", encoding="utf-8")
    fault_path = out_dir / "faulthandler.log"
    fault_f = fault_path.open("a", encoding="utf-8")
    faulthandler.enable(file=fault_f, all_threads=True)
    log_event(event_path, "process_start", pid=os.getpid(), ppid=os.getppid(), cwd=os.getcwd())

    def _on_signal(signum, frame):
        log_event(event_path, "signal", signum=int(signum), pid=os.getpid())
        faulthandler.dump_traceback(file=fault_f, all_threads=True)
        fault_f.flush()
        raise SystemExit(128 + int(signum))

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        try:
            signal.signal(sig, _on_signal)
        except Exception:
            pass

    def _on_exit():
        log_event(event_path, "process_exit", pid=os.getpid())
        try:
            fault_f.flush()
            fault_f.close()
        except Exception:
            pass

    atexit.register(_on_exit)


def load_index(cache_dir: str) -> Dict:
    path = Path(cache_dir) / "index.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def stable_val(meta: Dict, val_fraction: float, seed: int) -> bool:
    key = f"{meta.get('suite','unknown')}::{int(meta.get('episode_index', -1))}::{seed}"
    h = hashlib.md5(key.encode("utf-8")).hexdigest()
    bucket = int(h[:8], 16) / 0xFFFFFFFF
    return bucket < float(val_fraction)


def select_indices(metas: Sequence[Dict], args, train: bool) -> List[int]:
    out = []
    for i, meta in enumerate(metas):
        is_val = stable_val(meta, args.val_fraction, args.seed)
        if train != is_val:
            out.append(i)
    return out


def make_batch(shard: Dict, idxs: Sequence[int], device: torch.device) -> Dict[str, torch.Tensor]:
    idx = torch.as_tensor(idxs, dtype=torch.long)
    batch = {
        "token_feat": shard["token_feat"][idx].to(device=device, dtype=torch.float32, non_blocking=True),
        "pos": shard["pos"][idx].to(device=device, dtype=torch.float32, non_blocking=True),
        "cam_id": shard["cam_id"][idx].to(device=device, dtype=torch.long, non_blocking=True),
        "instr_embed": shard["instr_embed"][idx].to(device=device, dtype=torch.float32, non_blocking=True),
        "state": shard["state"][idx].to(device=device, dtype=torch.float32, non_blocking=True),
        "teacher": shard["teacher"][idx].to(device=device, dtype=torch.float32, non_blocking=True),
    }
    if "subset_teacher" in shard:
        batch["subset_teacher"] = shard["subset_teacher"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
    return batch


def shard_path(cache_dir: str, info: Dict) -> Path:
    return Path(cache_dir) / "shards" / info["file"]


def load_shard_file(path: Path, args) -> Dict:
    kwargs = {"map_location": "cpu", "weights_only": False}
    if bool(getattr(args, "torch_load_mmap", False)):
        kwargs["mmap"] = True
    return torch.load(path, **kwargs)


def make_scheduler(optimizer, total_steps: int, warmup_ratio: float):
    warmup = int(total_steps * float(warmup_ratio))

    def lr_lambda(step: int):
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        progress = float(step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def loss_for_batch(model, batch, args):
    logits = model(batch["token_feat"], batch["pos"], batch["cam_id"], batch["instr_embed"], batch["state"])
    return gate_loss(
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


def _iou_np(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / max(1, union))


@torch.no_grad()
def build_risk_supervision(logits, batch, args):
    """Build RiskHead inputs/targets from the same batch used for Gate training.

    中文说明：
    这里让 RiskHead 和 Gate 在同一次训练循环中学习，而不是先训练 Gate、
    再单独跑第二次 RiskHead 训练。RiskHead 的目标来自已有 subset_teacher：

    - 如果普通 causal top-k 与 redundancy-aware subset teacher 差很多，
      说明当前 top-k 有冗余风险，alpha_redundancy 应该更高。
    - 如果 subset teacher 改变了视角占比，说明当前视角预算有风险，
      alpha_view 应该更高。
    - semantic 当前没有独立 teacher，默认置 0；在线时仍可由 evidence/semantic
      特征辅助，但 learned head 不会凭空强行触发 semantic。

    注意：risk 特征使用 logits.detach()，因此 risk_loss 不反向改变 Gate 的
    排序学习，只训练 tiny RiskHead。Gate 仍由 rank/subset loss 学动作因果排序。
    """
    subset_teacher = batch.get("subset_teacher")
    if subset_teacher is None:
        return None, None
    if subset_teacher.dim() == 2:
        subset_teacher = subset_teacher.unsqueeze(1)
    keep_ratios = getattr(args, "keep_ratios", "0.9,0.7,0.5,0.3,0.1")
    keep_ratios = [float(x) for x in str(keep_ratios).replace(",", " ").split() if x.strip()]
    keep_ratios = keep_ratios[: subset_teacher.shape[1]]
    if not keep_ratios:
        return None, None

    risk_cfg = EvidenceRiskConfig(active_threshold=float(args.risk_active_threshold))
    xs, ys = [], []
    logits_cpu = logits.detach().float().cpu()
    token_cpu = batch["token_feat"].detach().float().cpu()
    instr_cpu = batch["instr_embed"].detach().float().cpu()
    cam_cpu = batch["cam_id"].detach().cpu()
    pos_cpu = batch["pos"].detach().cpu()
    subset_cpu = subset_teacher.detach().float().cpu()
    bsz = int(logits_cpu.shape[0])
    for b in range(bsz):
        scores = logits_cpu[b].numpy()
        cam_np = cam_cpu[b].numpy()
        pos_np = pos_cpu[b].numpy()
        feat = token_cpu[b]
        # Lightweight semantic prior used only as RiskHead supervision.
        # It is available from the cached LM-before token features and the
        # instruction embedding, so it adds no second VLA forward.
        instr = torch.nn.functional.normalize(instr_cpu[b], dim=-1)
        feat_norm = torch.nn.functional.normalize(feat, dim=-1)
        semantic_scores = (feat_norm @ instr).numpy()
        for ri, keep in enumerate(keep_ratios):
            base = topk_mask(scores, keep, cam_np, per_camera=True)
            subset = subset_cpu[b, ri].numpy() > 0.5
            features = risk_feature_dict(
                scores,
                base,
                cam_np,
                pos_np,
                semantic_scores=semantic_scores,
                token_features=feat,
                config=risk_cfg,
            )
            red = float(np.clip(1.0 - _iou_np(base, subset), 0.0, 1.0))
            view = float(np.clip(abs(selected_view_share(base, cam_np) - selected_view_share(subset, cam_np)) * 2.0, 0.0, 1.0))
            sem = float(np.clip(features.get("risk_semantic", 0.0), 0.0, 1.0))
            view *= float(args.risk_view_target_weight)
            sem *= float(args.risk_semantic_target_weight)
            xs.append(risk_feature_vector(features))
            ys.append(torch.tensor([red, view, sem], dtype=torch.float32))
    if not xs:
        return None, None
    return torch.stack(xs, dim=0), torch.stack(ys, dim=0)


def joint_loss_for_batch(model, risk_head, batch, args):
    logits = model(batch["token_feat"], batch["pos"], batch["cam_id"], batch["instr_embed"], batch["state"])
    gate_total, parts = gate_loss(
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
    risk_loss = logits.sum() * 0.0
    if risk_head is not None and bool(args.train_risk_head) and float(args.risk_weight) > 0:
        x, y = build_risk_supervision(logits, batch, args)
        if x is not None:
            x = x.to(device=logits.device, dtype=torch.float32)
            y = y.to(device=logits.device, dtype=torch.float32)
            pred = risk_head(x)
            risk_loss = torch.nn.functional.binary_cross_entropy(pred, y)
    total = gate_total + float(args.risk_weight) * risk_loss
    parts = dict(parts)
    parts["loss"] = float(total.detach())
    parts["gate_loss"] = float(gate_total.detach())
    parts["risk_loss"] = float(risk_loss.detach())
    return total, parts


def joint_loss_for_batch_with_safeguard(model, risk_head, safeguard_head, batch, args, *, seed: int = 0):
    logits = model(batch["token_feat"], batch["pos"], batch["cam_id"], batch["instr_embed"], batch["state"])
    gate_total, parts = gate_loss(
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
    risk_loss = logits.sum() * 0.0
    if risk_head is not None and bool(args.train_risk_head) and float(args.risk_weight) > 0:
        x, y = build_risk_supervision(logits, batch, args)
        if x is not None:
            x = x.to(device=logits.device, dtype=torch.float32)
            y = y.to(device=logits.device, dtype=torch.float32)
            pred = risk_head(x)
            risk_loss = torch.nn.functional.binary_cross_entropy(pred, y)

    safeguard_train_loss = logits.sum() * 0.0
    safeguard_rows = 0
    if safeguard_head is not None and bool(args.train_safeguard_head) and float(args.safeguard_weight) > 0:
        x_sg, y_sg = build_safeguard_supervision(
            logits,
            batch,
            keep_ratios=args.keep_ratios,
            use_fixed_keep_ratios=bool(args.safeguard_use_fixed_keep_ratios),
            random_keep_count=int(args.safeguard_random_keep_count),
            random_keep_min=float(args.safeguard_random_keep_min),
            random_keep_max=float(args.safeguard_random_keep_max),
            base_policy=str(args.safeguard_base_policy),
            min_budget_share=float(args.safeguard_min_budget_share),
            max_budget_share=float(args.safeguard_max_budget_share),
            max_repair_ratio=float(args.safeguard_max_repair_ratio),
            seed=int(seed),
        )
        safeguard_rows = int(x_sg.shape[0])
        if safeguard_rows > 0:
            pred = safeguard_head(x_sg.to(device=logits.device, dtype=torch.float32))
            safeguard_train_loss = safeguard_loss(
                pred,
                y_sg.to(device=logits.device, dtype=torch.float32),
                view_weight=float(args.safeguard_view_weight),
                repair_weight=float(args.safeguard_repair_weight),
                diversity_weight=float(args.safeguard_diversity_weight),
            )

    total = gate_total + float(args.risk_weight) * risk_loss + float(args.safeguard_weight) * safeguard_train_loss
    parts = dict(parts)
    parts["loss"] = float(total.detach())
    parts["gate_loss"] = float(gate_total.detach())
    parts["risk_loss"] = float(risk_loss.detach())
    parts["safeguard_loss"] = float(safeguard_train_loss.detach())
    parts["safeguard_rows"] = int(safeguard_rows)
    return total, parts


@torch.no_grad()
def evaluate(model, index, args, device, risk_head=None) -> Dict[str, float]:
    model.eval()
    losses = []
    overlaps = {0.9: [], 0.7: [], 0.5: [], 0.3: [], 0.1: []}
    seen = 0
    for info in index["shards"]:
        shard = load_shard_file(shard_path(args.cache_dir, info), args)
        idxs = select_indices(shard["meta"], args, train=False)
        if not idxs:
            continue
        for start in range(0, len(idxs), args.batch_size):
            sub = idxs[start : start + args.batch_size]
            if args.max_val_samples is not None and seen >= args.max_val_samples:
                break
            if args.max_val_samples is not None:
                sub = sub[: max(0, args.max_val_samples - seen)]
            batch = make_batch(shard, sub, device)
            logits = model(batch["token_feat"], batch["pos"], batch["cam_id"], batch["instr_embed"], batch["state"])
            loss, _ = joint_loss_for_batch(model, risk_head, batch, args)
            losses.append(float(loss.detach().cpu()))
            for keep in overlaps:
                overlaps[keep].append(overlap_at_keep(logits, batch["teacher"], batch["cam_id"], keep))
            seen += len(sub)
        del shard
        if args.max_val_samples is not None and seen >= args.max_val_samples:
            break
    out = {"val_loss": float(np.mean(losses)) if losses else float("nan"), "val_samples": int(seen)}
    for keep, vals in overlaps.items():
        out[f"overlap_keep_{keep:.1f}"] = float(np.mean(vals)) if vals else float("nan")
    out["overlap_mean"] = float(np.mean([out[k] for k in out if k.startswith("overlap_keep_")]))
    model.train()
    if risk_head is not None:
        risk_head.train()
    return out


def main():
    args = parse_args()
    # Keep multi-GPU sweeps from oversubscribing CPU threads.  Without this,
    # each training process may spawn ~200 BLAS/OpenMP threads; four concurrent
    # runs then fight each other and a 1s step can become 30s.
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
    resume_path = Path(args.resume_checkpoint) if args.resume_checkpoint else None
    resume_mode = resume_path is not None
    if resume_mode:
        metrics_path.touch(exist_ok=True)
        epoch_metrics_path.touch(exist_ok=True)
    else:
        metrics_path.write_text("", encoding="utf-8")
        epoch_metrics_path.write_text("", encoding="utf-8")

    index = load_index(args.cache_dir)
    first = load_shard_file(shard_path(args.cache_dir, index["shards"][0]), args)
    token_dim = int(first["token_feat"].shape[-1])
    del first
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = GateMLP(GateConfig(token_dim=token_dim, hidden_dim=args.hidden_dim, dropout=args.dropout)).to(device)
    risk_head = None
    params = list(model.parameters())
    if args.train_risk_head and float(args.risk_weight) > 0:
        risk_head = RiskHead(RiskHeadConfig(hidden_dim=args.risk_hidden_dim, dropout=args.risk_dropout)).to(device)
        params += list(risk_head.parameters())
    safeguard_head = None
    if args.train_safeguard_head and float(args.safeguard_weight) > 0:
        safeguard_head = SafeguardHead(
            SafeguardHeadConfig(hidden_dim=args.safeguard_hidden_dim, dropout=args.safeguard_dropout)
        ).to(device)
        params += list(safeguard_head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    num_records = int(index.get("num_records", sum(s.get("num_samples", 0) for s in index["shards"])))
    approx_train = int(num_records * (1.0 - args.val_fraction))
    if args.max_train_samples is not None:
        approx_train = min(approx_train, args.max_train_samples)
    steps_per_epoch = max(1, int(np.ceil(approx_train / max(1, args.batch_size))))
    total_steps = steps_per_epoch * max(1, args.epochs)
    scheduler = make_scheduler(opt, total_steps, args.warmup_ratio)
    resume_epoch = 0
    resume_metrics = {}
    if resume_mode:
        if not resume_path.exists():
            raise FileNotFoundError(resume_path)
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if ckpt.get("optimizer_state") is not None:
            opt.load_state_dict(ckpt["optimizer_state"])
        resume_epoch = int(ckpt.get("epoch", 0))
        resume_metrics = dict(ckpt.get("metrics", {}) or {})
        resume_global_step = int(resume_metrics.get("global_step", 0))
        scheduler.last_epoch = max(-1, resume_global_step)
        log_event(
            out_dir / "runtime_events.jsonl",
            "resume_checkpoint_loaded",
            checkpoint=str(resume_path),
            resume_epoch=resume_epoch,
            resume_global_step=resume_global_step,
        )
    init_metrics = {
        "token_dim": token_dim,
        "num_records": num_records,
        "joint_risk": bool(risk_head is not None),
        "joint_safeguard": bool(safeguard_head is not None),
    }
    if not resume_mode:
        save_checkpoint(out_dir / "init.pt", model, opt, 0, init_metrics, extra={"args": vars(args), "cache_index": index})
        if risk_head is not None:
            save_risk_head(out_dir / "init_risk.pt", risk_head, opt, extra={"args": vars(args), "gate_checkpoint": str(out_dir / "init.pt"), "metrics": init_metrics})
        if safeguard_head is not None:
            save_safeguard_head(
                out_dir / "init_safeguard.pt",
                safeguard_head,
                opt,
                extra={"args": vars(args), "gate_checkpoint": str(out_dir / "init.pt"), "metrics": init_metrics},
            )

    print("[config] " + json.dumps(vars(args), ensure_ascii=False, indent=2), flush=True)
    print("[train_start] " + json.dumps({"run_name": args.run_name, "num_records": num_records, "token_dim": token_dim, "steps_per_epoch_est": steps_per_epoch}, ensure_ascii=False), flush=True)

    history_path = out_dir / "history.json"
    if resume_mode and history_path.exists():
        previous_history = json.loads(history_path.read_text(encoding="utf-8")).get("history", [])
        history = [row for row in previous_history if int(row.get("epoch", 0)) <= resume_epoch]
    else:
        history = []
    best_overlap = max([float(row.get("overlap_mean", -1.0)) for row in history] + [-1.0])
    global_step = int(resume_metrics.get("global_step", 0)) if resume_mode else 0
    shard_infos = list(index["shards"])
    for epoch in range(resume_epoch + 1, args.epochs + 1):
        model.train()
        if risk_head is not None:
            risk_head.train()
        if safeguard_head is not None:
            safeguard_head.train()
        rng = random.Random(args.seed + epoch)
        rng.shuffle(shard_infos)
        rows = []
        train_seen = 0
        epoch_t0 = time.perf_counter()
        for shard_i, info in enumerate(shard_infos):
            current_shard_path = shard_path(args.cache_dir, info)
            shard_load_t0 = time.perf_counter()
            log_event(
                out_dir / "runtime_events.jsonl",
                "shard_load_start",
                epoch=epoch,
                shard_index=shard_i,
                shard_file=str(current_shard_path),
            )
            shard = load_shard_file(current_shard_path, args)
            log_event(
                out_dir / "runtime_events.jsonl",
                "shard_load_done",
                epoch=epoch,
                shard_index=shard_i,
                shard_file=str(current_shard_path),
                load_s=time.perf_counter() - shard_load_t0,
                num_meta=len(shard.get("meta", [])),
            )
            idxs = select_indices(shard["meta"], args, train=True)
            rng.shuffle(idxs)
            for start in range(0, len(idxs), args.batch_size):
                sub = idxs[start : start + args.batch_size]
                if args.max_train_samples is not None and train_seen >= args.max_train_samples:
                    break
                if args.max_train_samples is not None:
                    sub = sub[: max(0, args.max_train_samples - train_seen)]
                t0 = time.perf_counter()
                batch = make_batch(shard, sub, device)
                load_s = time.perf_counter() - t0
                t1 = time.perf_counter()
                loss, parts = joint_loss_for_batch_with_safeguard(
                    model,
                    risk_head,
                    safeguard_head,
                    batch,
                    args,
                    seed=int(args.seed + epoch * 1000003 + global_step),
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                scheduler.step()
                train_s = time.perf_counter() - t1
                global_step += 1
                train_seen += len(sub)
                rows.append(parts)
                if global_step % max(1, args.log_every) == 0 or global_step == 1:
                    row = {
                        "type": "train_step",
                        "epoch": epoch,
                        "global_step": global_step,
                        "lr": float(opt.param_groups[0]["lr"]),
                        "batch_size": len(sub),
                        "train_seen_epoch": train_seen,
                        "loss": float(parts["loss"]),
                        "gate_loss": float(parts.get("gate_loss", parts["loss"])),
                        "rank_loss": float(parts["rank_loss"]),
                        "dist_loss": float(parts["dist_loss"]),
                        "subset_loss": float(parts.get("subset_loss", 0.0)),
                        "risk_loss": float(parts.get("risk_loss", 0.0)),
                        "safeguard_loss": float(parts.get("safeguard_loss", 0.0)),
                        "safeguard_rows": int(parts.get("safeguard_rows", 0)),
                        "cache_load_s": load_s,
                        "train_s": train_s,
                        "time_unix": time.time(),
                    }
                    append_jsonl(metrics_path, row)
                    print("[train_step] " + json.dumps(row, ensure_ascii=False), flush=True)
                if args.dry_run:
                    break
            del shard
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if args.dry_run or (args.max_train_samples is not None and train_seen >= args.max_train_samples):
                break

        val = evaluate(model, index, args, device, risk_head=risk_head)
        epoch_metrics = {
            "epoch": epoch,
            "global_step": global_step,
            "train_samples": train_seen,
            "train_loss": float(np.mean([x["loss"] for x in rows])) if rows else float("nan"),
            "train_gate_loss": float(np.mean([x.get("gate_loss", x["loss"]) for x in rows])) if rows else float("nan"),
            "train_risk_loss": float(np.mean([x.get("risk_loss", 0.0) for x in rows])) if rows else float("nan"),
            "train_safeguard_loss": float(np.mean([x.get("safeguard_loss", 0.0) for x in rows])) if rows else float("nan"),
            "train_safeguard_rows": int(np.sum([x.get("safeguard_rows", 0) for x in rows])) if rows else 0,
            **val,
            "lr": float(opt.param_groups[0]["lr"]),
            "epoch_s": time.perf_counter() - epoch_t0,
            "time_unix": time.time(),
        }
        history.append(epoch_metrics)
        write_json(out_dir / "history.json", {"history": history})
        append_jsonl(epoch_metrics_path, {"type": "epoch", **epoch_metrics})
        save_checkpoint(out_dir / "last.pt", model, opt, epoch, epoch_metrics, extra={"args": vars(args), "cache_index": index})
        if risk_head is not None:
            save_risk_head(out_dir / "last_risk.pt", risk_head, opt, extra={"args": vars(args), "gate_checkpoint": str(out_dir / "last.pt"), "metrics": epoch_metrics})
        if safeguard_head is not None:
            save_safeguard_head(
                out_dir / "last_safeguard.pt",
                safeguard_head,
                opt,
                extra={"args": vars(args), "gate_checkpoint": str(out_dir / "last.pt"), "metrics": epoch_metrics},
            )
        if args.save_every_epoch:
            save_checkpoint(out_dir / f"epoch_{epoch:03d}.pt", model, opt, epoch, epoch_metrics, extra={"args": vars(args), "cache_index": index})
            if risk_head is not None:
                save_risk_head(out_dir / f"epoch_{epoch:03d}_risk.pt", risk_head, opt, extra={"args": vars(args), "gate_checkpoint": str(out_dir / f"epoch_{epoch:03d}.pt"), "metrics": epoch_metrics})
            if safeguard_head is not None:
                save_safeguard_head(
                    out_dir / f"epoch_{epoch:03d}_safeguard.pt",
                    safeguard_head,
                    opt,
                    extra={"args": vars(args), "gate_checkpoint": str(out_dir / f"epoch_{epoch:03d}.pt"), "metrics": epoch_metrics},
                )
        if float(val["overlap_mean"]) > best_overlap:
            best_overlap = float(val["overlap_mean"])
            save_checkpoint(out_dir / "best.pt", model, opt, epoch, epoch_metrics, extra={"args": vars(args), "cache_index": index})
            if risk_head is not None:
                save_risk_head(out_dir / "best_risk.pt", risk_head, opt, extra={"args": vars(args), "gate_checkpoint": str(out_dir / "best.pt"), "metrics": epoch_metrics})
            if safeguard_head is not None:
                save_safeguard_head(
                    out_dir / "best_safeguard.pt",
                    safeguard_head,
                    opt,
                    extra={"args": vars(args), "gate_checkpoint": str(out_dir / "best.pt"), "metrics": epoch_metrics},
                )
        print("[epoch] " + json.dumps(epoch_metrics, ensure_ascii=False), flush=True)
        if args.dry_run:
            break
    print(f"[done] checkpoints in {out_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        # Keep a final traceback in stdout/stderr for nohup logs.  The
        # faulthandler file already captures fatal signals; this catches normal
        # Python exceptions and KeyboardInterrupt/SystemExit breadcrumbs.
        print("[fatal] " + json.dumps({"exc_type": type(exc).__name__, "message": str(exc)}, ensure_ascii=False), flush=True)
        traceback.print_exc()
        raise
