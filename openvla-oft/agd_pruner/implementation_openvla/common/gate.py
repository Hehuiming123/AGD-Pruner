#!/usr/bin/env python3
"""Lightweight Gate scorer shared by OpenVLA-OFT AGD pruning V1/V2.

This mirrors the AGD ranker design: score LM-before visual tokens,
train on gradient-sensitivity rankings, and do hard per-camera top-k deletion only
at inference.

中文说明：
Gate 是我们方法的核心可学习打分器。它不直接预测动作，而是学习
“哪个视觉 token 对动作输出更敏感/更重要”的排序。

训练监督来自离线生成的 gradient-sensitivity label：
V1 使用 self-action objective，V2 使用 expert-residual objective。
推理时 Gate 在 LLM forward 前给视觉 token 打分，随后删除低分 token。
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GateConfig:
    # LM-before visual token 的维度，也就是 OpenVLA-OFT 投影进 LLM 前后的 token feature 维度。
    token_dim: int
    # MLP 隐层宽度。OpenVLA-OFT token 数更多，后续 retune 中用过 hidden_dim=512。
    hidden_dim: int = 256
    # 2D patch/grid 位置编码维度。
    pos_dim: int = 32
    # camera/view id embedding 维度，用来区分 global view 和 wrist view。
    cam_dim: int = 16
    # 指令 embedding 投影维度，让 Gate 知道当前任务语义。
    instr_dim: int = 128
    # 机器人 proprio/state 投影维度，让 Gate 看到当前机器人状态。
    state_dim: int = 32
    num_cameras: int = 2
    proprio_dim: int = 8
    dropout: float = 0.1
    use_state: bool = True
    model_type: str = "OpenVLAGateMLP"


class GateMLP(nn.Module):
    def __init__(self, config: GateConfig):
        super().__init__()
        self.config = config
        # token_norm 让不同样本/不同层输出的 token feature 尺度更稳定。
        self.token_norm = nn.LayerNorm(config.token_dim)
        # pos_proj 把归一化二维坐标映射成可学习位置特征。
        self.pos_proj = nn.Sequential(nn.Linear(2, config.pos_dim), nn.GELU(), nn.LayerNorm(config.pos_dim))
        # cam_emb 显式告诉 Gate 每个 token 来自哪个相机视角。
        self.cam_emb = nn.Embedding(config.num_cameras, config.cam_dim)
        # instr_proj 将 instruction embedding 压到轻量维度，并广播到每个视觉 token。
        self.instr_proj = nn.Sequential(
            nn.Linear(config.token_dim, config.instr_dim), nn.GELU(), nn.LayerNorm(config.instr_dim)
        )
        # state_proj 用于加入 robot state/proprioception；如果 use_state=False 则不拼接。
        self.state_proj = nn.Sequential(
            nn.Linear(config.proprio_dim, config.state_dim), nn.GELU(), nn.LayerNorm(config.state_dim)
        )
        in_dim = config.token_dim + config.pos_dim + config.cam_dim + config.instr_dim
        if config.use_state:
            in_dim += config.state_dim
        self.score_net = nn.Sequential(
            nn.Linear(in_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(
        self,
        token_feat: torch.Tensor,
        pos: torch.Tensor,
        cam_id: torch.Tensor,
        instr_embed: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # 输入形状：
        # token_feat: [B, N, D]，N 是视觉 token 数。
        # pos: [B, N, 2]，每个 token 在对应 camera 网格中的归一化坐标。
        # cam_id: [B, N]，camera/view id。
        # instr_embed: [B, D]，语言指令表征。
        # state: [B, proprio_dim]，机器人状态。
        #
        # 输出：
        # logits: [B, N]，每个视觉 token 的 causal importance score。
        bsz, n_tok, _ = token_feat.shape
        token = self.token_norm(token_feat.float())
        pos_emb = self.pos_proj(pos.float())
        cam_emb = self.cam_emb(cam_id.long().clamp(0, self.config.num_cameras - 1))
        instr = self.instr_proj(instr_embed.float()).unsqueeze(1).expand(bsz, n_tok, -1)
        pieces = [token, pos_emb, cam_emb, instr]
        if self.config.use_state:
            if state is None:
                state = token_feat.new_zeros((bsz, self.config.proprio_dim), dtype=torch.float32)
            state_emb = self.state_proj(state.float()).unsqueeze(1).expand(bsz, n_tok, -1)
            pieces.append(state_emb)
        # 对每个 token 独立输出一个 logit。后续真正关心的是排序/top-k overlap，
        # 不要求 logit 的绝对数值和 teacher gradient 完全一致。
        return self.score_net(torch.cat(pieces, dim=-1)).squeeze(-1)


def make_gate_metadata(n_vis: int, num_images: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    # 根据视觉 token 数和图像/视角数量构造 Gate 所需的 pos 与 cam_id。
    # 这一步假设每个视角的视觉 token 在序列中连续排列。
    if n_vis <= 0:
        raise ValueError("n_vis must be positive")
    num_images = max(1, int(num_images))
    if n_vis % num_images != 0:
        segments = [(0, n_vis, 0)]
    else:
        per = n_vis // num_images
        segments = [(i * per, (i + 1) * per, i) for i in range(num_images)]
    pos = torch.zeros((n_vis, 2), dtype=torch.float32, device=device)
    cam = torch.zeros((n_vis,), dtype=torch.long, device=device)
    for start, end, cam_id in segments:
        # 将每个视角内的一维 token 序列近似映射成二维网格坐标。
        seg_n = end - start
        h = max(1, int(round(math.sqrt(seg_n))))
        w = int(math.ceil(seg_n / h))
        rows = torch.arange(seg_n, device=device) // w
        cols = torch.arange(seg_n, device=device) % w
        pos[start:end, 0] = rows.float() / max(h - 1, 1)
        pos[start:end, 1] = cols.float() / max(w - 1, 1)
        cam[start:end] = min(cam_id, num_images - 1)
    return pos, cam


def normalized_teacher_scores(record: Dict, key: str = "causal_scores_log1p_sum_norm") -> np.ndarray:
    # 标签中保存的 gradient-sensitivity score 可能有不同字段名。
    # 这里统一读取并归一化成分布，便于 listwise distillation 或排序损失使用。
    scores = np.asarray(record.get(key, record.get("causal_scores", [])), dtype=np.float32).reshape(-1)
    if scores.size == 0:
        raise ValueError("Missing causal score label.")
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    total = float(scores.sum())
    return scores / total if total > 0 else np.ones_like(scores) / max(1, scores.size)


def listwise_distillation_loss(logits, teacher, cam_ids, temperature=1.0, eps=1e-8):
    # 分布蒸馏损失：让 Gate 在每个 camera 内输出的 softmax 分布接近 teacher 分布。
    # 这更关注整体分布形状，但我们实验中主要指标是 top-k 排序，因此 dist_weight 常设较小或 0。
    losses = []
    for cam in torch.unique(cam_ids).tolist():
        mask = cam_ids == int(cam)
        z = logits[mask] / float(temperature)
        y = teacher[mask].float()
        y = y / y.sum().clamp_min(eps)
        losses.append(-(y * F.log_softmax(z, dim=-1)).sum())
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def pairwise_rank_loss(logits, teacher, cam_ids, pairs_per_camera=128, high_frac=0.25, low_frac=0.50, margin=0.1):
    # 原始硬排序损失：
    # 每个 camera 内取 teacher top high_frac 作为 high tokens，
    # teacher bottom low_frac 作为 low tokens，
    # 采样 high-low pair，约束 Gate(high) > Gate(low) + margin。
    losses = []
    for cam in torch.unique(cam_ids).tolist():
        idx = torch.nonzero(cam_ids == int(cam), as_tuple=True)[0]
        if idx.numel() < 2:
            continue
        order = torch.argsort(teacher[idx], descending=True)
        n_high = max(1, int(round(idx.numel() * high_frac)))
        n_low = max(1, int(round(idx.numel() * low_frac)))
        high = idx[order[:n_high]]
        low = idx[order[-n_low:]]
        hi = high[torch.randint(0, high.numel(), (pairs_per_camera,), device=logits.device)]
        lo = low[torch.randint(0, low.numel(), (pairs_per_camera,), device=logits.device)]
        losses.append(F.relu(float(margin) - logits[hi] + logits[lo]).mean())
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def all_rank_pairwise_loss(
    logits: torch.Tensor,
    teacher: torch.Tensor,
    cam_ids: torch.Tensor,
    pairs_per_camera: int = 256,
    margin: float = 0.05,
    temperature: float = 0.2,
    gap_weight: float = 1.0,
    scope: str = "global",
) -> torch.Tensor:
    """Sample pairwise constraints from the whole teacher ordering.

    Unlike `multi_keep_boundary_rank_loss`, this loss does not privilege any
    deployment keep ratio.  It samples token pairs across the entire camera-wise
    ranking, orients each pair according to the gradient-sensitivity teacher, and
    gives larger weight to pairs with a clearer teacher-score gap.

    中文说明：
    这个损失对应用户一直强调的目标：Gate 应该学习一个完整的重要性排序，
    而不是只学 keep=0.7/0.5/0.3/0.1 这些固定剪枝边界。

    因此它不定义 top25% / bottom50%，也不围绕固定 keep boundary。
    默认 scope=global，即在全部视觉 token 内随机采样任意两个 token，
    可以学习跨 camera 的相对排序，适配 global/bounded top-k。
    如果 scope=per_camera，则退化为每个 camera 内独立采样 pair。

      teacher_i > teacher_j  =>  约束 gate_i > gate_j

    teacher gap 越大，pair 权重越高；gap 很小的 pair 权重低，降低标签噪声影响。
    """
    losses = []
    tau = max(float(temperature), 1e-6)
    scope = str(scope).lower()
    if scope in {"global", "all", "cross_camera"}:
        groups = [torch.arange(logits.numel(), device=logits.device, dtype=torch.long)]
        pairs_each = max(1, int(pairs_per_camera))
    elif scope in {"per_camera", "camera"}:
        groups = [torch.nonzero(cam_ids == int(cam), as_tuple=True)[0] for cam in torch.unique(cam_ids).tolist()]
        pairs_each = max(1, int(pairs_per_camera))
    else:
        raise ValueError(f"Unknown all-rank pair scope: {scope}")
    for idx in groups:
        n = int(idx.numel())
        if n < 2:
            continue
        a = idx[torch.randint(0, n, (pairs_each,), device=logits.device)]
        b = idx[torch.randint(0, n, (pairs_each,), device=logits.device)]
        same = a == b
        if bool(same.any()):
            b[same] = idx[(torch.randint(0, n - 1, (int(same.sum().item()),), device=logits.device) + 1) % n]

        ta = teacher[a].float()
        tb = teacher[b].float()
        hi = torch.where(ta >= tb, a, b)
        lo = torch.where(ta >= tb, b, a)
        teacher_gap = torch.abs(ta - tb).clamp_min(0.0)

        score_gap = logits[hi] - logits[lo]
        base = F.softplus((float(margin) - score_gap) / tau) * tau
        if gap_weight > 0:
            denom = teacher_gap.detach().mean().clamp_min(1e-8)
            pair_w = (1.0 + float(gap_weight) * teacher_gap / denom).clamp(max=5.0)
            base = base * pair_w
        losses.append(base.mean())
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def _parse_float_list(values: str | Iterable[float]) -> List[float]:
    if isinstance(values, str):
        return [float(x) for x in values.replace(",", " ").split() if x.strip()]
    return [float(x) for x in values]


def multi_keep_boundary_rank_loss(
    logits: torch.Tensor,
    teacher: torch.Tensor,
    cam_ids: torch.Tensor,
    pairs_per_camera: int = 128,
    keep_ratios: str | Iterable[float] = "0.9,0.7,0.5,0.3",
    keep_weights: str | Iterable[float] = "0.1,0.2,0.3,0.4",
    margin: float = 0.05,
    temperature: float = 0.2,
    boundary_width: float = 0.15,
    boundary_boost: float = 4.0,
    gap_weight: float = 1.0,
) -> torch.Tensor:
    """Rank tokens around the deployment keep boundaries.

    This mirrors the AGD pairwise ranking loss.  Instead of only sampling top-25% vs
    bottom-50% pairs, it samples positive/negative pairs around every tested
    keep ratio, so the Gate learns the cuts used at prune 10/30/50/70%.
    """
    # multi-keep boundary rank 的动机：
    # 在线评估会用多个固定剪枝率，例如 keep=0.9/0.7/0.5/0.3/0.1。
    # 如果只学 top25% vs bottom50%，Gate 不一定学好每个剪枝边界附近的排序。
    # 因此这里围绕每个 keep boundary 采样正负 pair，重点优化部署时真正会被切开的边界。
    keep_ratios_l = _parse_float_list(keep_ratios)
    keep_weights_l = _parse_float_list(keep_weights)
    if len(keep_ratios_l) != len(keep_weights_l):
        raise ValueError(f"keep_ratios length {len(keep_ratios_l)} != keep_weights length {len(keep_weights_l)}")
    weight_sum = max(sum(keep_weights_l), 1e-8)
    keep_weights_l = [w / weight_sum for w in keep_weights_l]

    losses = []
    pairs_each = max(1, int(round(pairs_per_camera / max(1, len(keep_ratios_l)))))
    tau = max(float(temperature), 1e-6)
    for cam in torch.unique(cam_ids).tolist():
        idx = torch.nonzero(cam_ids == int(cam), as_tuple=True)[0]
        n = idx.numel()
        if n < 2:
            continue
        order = torch.argsort(teacher[idx].float(), descending=True)
        ranked = idx[order]
        ranks = torch.arange(n, device=logits.device, dtype=torch.float32)
        for keep, keep_w in zip(keep_ratios_l, keep_weights_l):
            # ranked[:k] 是该 keep ratio 下 teacher 希望保留的 token，
            # ranked[k:] 是希望删除的 token。
            k = max(1, min(n - 1, int(round(n * float(keep)))))
            pos = ranked[:k]
            neg = ranked[k:]
            if pos.numel() == 0 or neg.numel() == 0:
                continue
            bw = max(1.0, float(boundary_width) * n)
            # boundary_boost 让靠近边界的 token 更容易被采样。
            # 因为这些 token 最容易在 prune50/prune70 等实际剪枝率下决定成败。
            pos_dist = (float(k - 1) - ranks[:k]).clamp_min(0.0)
            neg_dist = (ranks[k:] - float(k)).clamp_min(0.0)
            pos_prob = 1.0 + float(boundary_boost) * torch.exp(-pos_dist / bw)
            neg_prob = 1.0 + float(boundary_boost) * torch.exp(-neg_dist / bw)
            hi = pos[torch.multinomial(pos_prob, pairs_each, replacement=True)]
            lo = neg[torch.multinomial(neg_prob, pairs_each, replacement=True)]

            score_gap = logits[hi] - logits[lo]
            # softplus 版本比 hinge 更平滑，避免 margin 附近梯度突然消失。
            base = F.softplus((float(margin) - score_gap) / tau) * tau
            if gap_weight > 0:
                # teacher_gap 大的 pair 更确定，权重更高；
                # teacher 分数很接近的 pair 则权重较低，减少标签噪声影响。
                teacher_gap = (teacher[hi].float() - teacher[lo].float()).clamp_min(0.0)
                denom = teacher_gap.detach().mean().clamp_min(1e-8)
                pair_w = (1.0 + float(gap_weight) * teacher_gap / denom).clamp(max=5.0)
                base = base * pair_w
            losses.append(base.mean() * float(keep_w))
    return torch.stack(losses).sum() if losses else logits.sum() * 0.0


def gate_loss(
    logits,
    teacher,
    cam_ids,
    subset_teacher=None,
    dist_weight=0.0,
    subset_weight=0.0,
    temperature=1.0,
    pairs_per_camera=128,
    margin=0.1,
    rank_strategy: str = "hard_pairwise",
    keep_ratios: str | Iterable[float] = "0.9,0.7,0.5,0.3",
    keep_weights: str | Iterable[float] = "0.1,0.2,0.3,0.4",
    rank_temperature: float = 0.2,
    boundary_width: float = 0.15,
    boundary_boost: float = 4.0,
    gap_weight: float = 1.0,
    rank_scope: str = "global",
):
    # Gate 总损失：
    # rank_loss 是主体，直接优化 token 排序；
    # dist_loss 是可选分布蒸馏项，用 dist_weight 控制。
    # 当前 retune 更偏向 rank-only / multi-keep boundary，因为在线剪枝关心 top-k overlap。
    ranks, dists = [], []
    for b in range(logits.shape[0]):
        if rank_strategy == "hard_pairwise":
            rank = pairwise_rank_loss(logits[b], teacher[b], cam_ids[b], pairs_per_camera, margin=margin)
        elif rank_strategy == "all_rank_pairwise":
            rank = all_rank_pairwise_loss(
                logits[b],
                teacher[b],
                cam_ids[b],
                pairs_per_camera=pairs_per_camera,
                margin=margin,
                temperature=rank_temperature,
                gap_weight=gap_weight,
                scope=rank_scope,
            )
        elif rank_strategy == "multi_keep_boundary":
            rank = multi_keep_boundary_rank_loss(
                logits[b],
                teacher[b],
                cam_ids[b],
                pairs_per_camera=pairs_per_camera,
                keep_ratios=keep_ratios,
                keep_weights=keep_weights,
                margin=margin,
                temperature=rank_temperature,
                boundary_width=boundary_width,
                boundary_boost=boundary_boost,
                gap_weight=gap_weight,
            )
        else:
            raise ValueError(f"Unknown rank_strategy: {rank_strategy}")
        ranks.append(rank)
        dists.append(listwise_distillation_loss(logits[b], teacher[b], cam_ids[b], temperature))
    rank = torch.stack(ranks).mean()
    dist = torch.stack(dists).mean()
    subset = logits.sum() * 0.0
    if subset_teacher is not None and float(subset_weight) > 0:
        y = subset_teacher.float().to(device=logits.device)
        if y.dim() == 2:
            y = y.unsqueeze(1)
        # subset_teacher: [B, R, N]，R 是不同 keep ratio 下的 MMR subset target。
        # 一个 Gate logit 需要同时拟合多个 fixed-budget subset，所以把 logits 广播到 R 维。
        z = logits.unsqueeze(1).expand_as(y)
        # 正负样本极不平衡，尤其 keep=0.1。这里使用按 keep ratio 自动估计的 pos_weight，
        # 让 BCE 更关注被 MMR teacher 选中的 token，而不会被大量负样本淹没。
        pos = y.sum(dim=-1, keepdim=True).clamp_min(1.0)
        neg = (y.shape[-1] - pos).clamp_min(1.0)
        pos_weight = (neg / pos).clamp(max=20.0)
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        weights = torch.where(y > 0.5, pos_weight, torch.ones_like(y))
        subset = (bce * weights).mean()
    loss = rank + float(dist_weight) * dist + float(subset_weight) * subset
    return loss, {
        "loss": float(loss.detach()),
        "rank_loss": float(rank.detach()),
        "dist_loss": float(dist.detach()),
        "subset_loss": float(subset.detach()),
    }


@torch.no_grad()
def overlap_at_keep(logits, teacher, cam_ids, keep_ratio: float) -> float:
    # 验证指标：Gate top-k 与 teacher gradient oracle top-k 的重合率。
    # 这是比 loss 更贴近剪枝目标的指标。
    overlaps = []
    for b in range(logits.shape[0]):
        for cam in torch.unique(cam_ids[b]).tolist():
            idx = torch.nonzero(cam_ids[b] == int(cam), as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            k = max(1, min(idx.numel(), int(round(idx.numel() * keep_ratio))))
            gate_top = set(idx[torch.topk(logits[b, idx], k=k).indices].cpu().tolist())
            teacher_top = set(idx[torch.topk(teacher[b, idx], k=k).indices].cpu().tolist())
            overlaps.append(len(gate_top & teacher_top) / max(1, k))
    return float(np.mean(overlaps)) if overlaps else 0.0


def save_checkpoint(path: str | Path, model: GateMLP, optimizer, epoch: int, metrics: Dict, extra: Optional[Dict] = None):
    # 保存 Gate 权重和训练配置，后续在线 server 直接加载 best.pt 进行 token 打分。
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "openvla_oft_gate_checkpoint",
        "config": asdict(model.config),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "epoch": int(epoch),
        "metrics": metrics,
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, device="cuda"):
    # 在线推理和离线 MSE 都通过这个入口恢复 Gate。
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GateMLP(GateConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def write_json(path: str | Path, data: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
