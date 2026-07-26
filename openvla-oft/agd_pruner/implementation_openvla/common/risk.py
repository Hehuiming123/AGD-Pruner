"""Evidence-conditioned risk scoring for guarded causal token selection.

This module provides two compatible ways to decide whether V1.5 safeguards
should modify a causal Gate top-k mask:

1. Training-free evidence risk:
   derive risk from current-frame score/mask structure, such as spatial
   concentration, view imbalance, semantic miss, and top-k margin.
2. Learned RiskHead:
   a tiny MLP that consumes the same scalar evidence features and predicts
   module strengths for redundancy, view-budget, and semantic safeguards.

Both paths are lightweight and run before the LLM forward.  They never change
the fixed keep budget K; they only decide whether/how strongly to repair the
selected subset.

中文说明：
这里不是根据“剪枝率到了 70% 就触发”这种人工规则，而是根据当前帧的证据
判断 causal top-k 是否有结构风险。RiskHead 也是小模型，只输入几个统计量，
不需要二次 VLA forward。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn


@dataclass
class EvidenceRiskConfig:
    # Thresholds define what "risky" means for current-frame evidence.  They are
    # not prune-rate thresholds.
    spatial_concentration_threshold: float = 0.25
    view_low: float = 0.35
    view_high: float = 0.65
    semantic_iou_threshold: float = 0.25
    score_margin_threshold: float = 0.08
    feature_similarity_threshold: float = 0.35

    # Evidence aggregation.  Keep these few and interpretable for papers.
    weight_concentration: float = 1.0
    weight_view: float = 1.0
    weight_semantic: float = 1.0
    weight_uncertainty: float = 0.5
    weight_similarity: float = 0.5
    bias: float = -0.8
    temperature: float = 4.0
    active_threshold: float = 0.50


@dataclass
class RiskHeadConfig:
    input_dim: int = 8
    hidden_dim: int = 32
    dropout: float = 0.05
    output_dim: int = 3  # redundancy, view, semantic
    model_type: str = "OpenVLARiskHead"


class RiskHead(nn.Module):
    """Tiny risk predictor over scalar selector diagnostics.

    Input features are produced by :func:`risk_feature_vector`.
    Output is sigmoid alpha values:
      [alpha_redundancy, alpha_view, alpha_semantic]
    """

    def __init__(self, config: RiskHeadConfig):
        super().__init__()
        self.config = config
        self.net = nn.Sequential(
            nn.LayerNorm(config.input_dim),
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(features.float()))


def save_risk_head(path: str | Path, model: RiskHead, optimizer=None, extra: Optional[Dict] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "openvla_oft_risk_head_checkpoint",
        "config": asdict(model.config),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_risk_head(path: str | Path, device="cuda") -> tuple[RiskHead, Dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = RiskHead(RiskHeadConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def _normalize01(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return x
    lo = float(x.min())
    hi = float(x.max())
    if hi - lo < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def _groups(cam_ids: np.ndarray, n: int) -> list[tuple[int, np.ndarray]]:
    cam_ids = np.asarray(cam_ids).reshape(-1)
    if cam_ids.size != n:
        return [(0, np.arange(n, dtype=np.int64))]
    out = []
    for cam in sorted(set(cam_ids.tolist())):
        idx = np.where(cam_ids == cam)[0].astype(np.int64)
        if idx.size:
            out.append((int(cam), idx))
    return out or [(0, np.arange(n, dtype=np.int64))]


def _topk_local(scores: np.ndarray, k: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    k = max(0, min(int(k), int(scores.size)))
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    if k >= scores.size:
        return np.arange(scores.size, dtype=np.int64)
    return np.argpartition(-scores, k - 1)[:k].astype(np.int64)


def selected_view_share(mask: np.ndarray, cam_ids: np.ndarray) -> float:
    """Return dominant-view share among selected tokens."""
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if not mask.any():
        return 0.5
    shares = []
    for _, idx in _groups(cam_ids, mask.size):
        shares.append(float(mask[idx].sum() / max(1, mask.sum())))
    return float(max(shares)) if shares else 0.5


def causal_mass_view_share(scores: np.ndarray, cam_ids: np.ndarray) -> float:
    scores = _normalize01(scores)
    vals = []
    for _, idx in _groups(cam_ids, scores.size):
        vals.append(float(np.maximum(scores[idx], 0.0).sum()))
    total = max(sum(vals), 1e-8)
    return float(max(vals) / total) if vals else 0.5


def spatial_concentration(mask: np.ndarray, cam_ids: np.ndarray, positions: np.ndarray, grid: int = 4) -> float:
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    pos = np.asarray(positions, dtype=np.float32).reshape(mask.size, -1)
    if pos.shape[1] < 2 or not mask.any():
        return 0.0
    vals = []
    for _, idx in _groups(cam_ids, mask.size):
        sel = idx[mask[idx]]
        if sel.size <= 1:
            continue
        xy = np.clip(pos[sel, :2], 0.0, 0.999999)
        bins = np.floor(xy * int(grid)).astype(np.int64)
        flat = bins[:, 0] * int(grid) + bins[:, 1]
        counts = np.bincount(flat, minlength=int(grid) * int(grid))
        vals.append(float(counts.max() / max(1, sel.size)))
    return float(max(vals)) if vals else 0.0


def semantic_iou(scores: np.ndarray, semantic_scores: Optional[np.ndarray], cam_ids: np.ndarray, mask: np.ndarray) -> float:
    if semantic_scores is None:
        return 1.0
    sem = _normalize01(semantic_scores)[: len(scores)]
    scores = _normalize01(scores)[: len(scores)]
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    ious = []
    for _, idx in _groups(cam_ids, scores.size):
        k = int(mask[idx].sum())
        if k <= 0:
            continue
        causal_local = set(np.where(mask[idx])[0].tolist())
        sem_local = set(_topk_local(sem[idx], k).tolist())
        union = len(causal_local | sem_local)
        ious.append(len(causal_local & sem_local) / max(1, union))
    return float(np.mean(ious)) if ious else 1.0


def topk_margin(scores: np.ndarray, mask: np.ndarray) -> float:
    """Normalized gap between weakest kept and strongest dropped token."""
    s = _normalize01(scores)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if not mask.any() or mask.all():
        return 1.0
    return float(max(0.0, s[mask].min() - s[~mask].max()))


def mean_selected_similarity(token_features: torch.Tensor | None, mask: np.ndarray) -> float:
    if token_features is None:
        return 0.0
    if token_features.dim() == 3:
        token_features = token_features[0]
    mask_t = torch.as_tensor(mask, device=token_features.device, dtype=torch.bool)
    feat = token_features[mask_t]
    if feat.shape[0] <= 1:
        return 0.0
    feat = torch.nn.functional.normalize(feat.float(), dim=-1)
    sim = feat @ feat.T
    tri = torch.triu_indices(sim.shape[0], sim.shape[1], offset=1, device=sim.device)
    return float(sim[tri[0], tri[1]].mean().detach().cpu().item()) if tri.shape[1] else 0.0


def risk_feature_dict(
    scores: np.ndarray,
    mask: np.ndarray,
    cam_ids: np.ndarray,
    positions: np.ndarray,
    *,
    semantic_scores: Optional[np.ndarray] = None,
    token_features: torch.Tensor | None = None,
    config: EvidenceRiskConfig | None = None,
) -> Dict[str, float]:
    cfg = config or EvidenceRiskConfig()
    conc = spatial_concentration(mask, cam_ids, positions, grid=4)
    selected_share = selected_view_share(mask, cam_ids)
    mass_share = causal_mass_view_share(scores, cam_ids)
    sem_iou = semantic_iou(scores, semantic_scores, cam_ids, mask)
    margin = topk_margin(scores, mask)
    sim = mean_selected_similarity(token_features, mask)

    concentration_risk = max(0.0, (conc - cfg.spatial_concentration_threshold) / max(1e-6, 1.0 - cfg.spatial_concentration_threshold))
    view_excess = max(0.0, selected_share - cfg.view_high, cfg.view_low - (1.0 - selected_share))
    mass_excess = max(0.0, mass_share - cfg.view_high, cfg.view_low - (1.0 - mass_share))
    view_risk = min(1.0, max(view_excess, mass_excess) / max(1e-6, 1.0 - cfg.view_high))
    semantic_risk = max(0.0, (cfg.semantic_iou_threshold - sem_iou) / max(1e-6, cfg.semantic_iou_threshold))
    uncertainty_risk = max(0.0, (cfg.score_margin_threshold - margin) / max(1e-6, cfg.score_margin_threshold))
    similarity_risk = max(0.0, (sim - cfg.feature_similarity_threshold) / max(1e-6, 1.0 - cfg.feature_similarity_threshold))

    logit = (
        cfg.bias
        + cfg.weight_concentration * concentration_risk
        + cfg.weight_view * view_risk
        + cfg.weight_semantic * semantic_risk
        + cfg.weight_uncertainty * uncertainty_risk
        + cfg.weight_similarity * similarity_risk
    )
    aggregate = float(1.0 / (1.0 + np.exp(-cfg.temperature * logit)))
    return {
        "spatial_concentration": float(conc),
        "selected_view_share": float(selected_share),
        "causal_mass_view_share": float(mass_share),
        "semantic_iou": float(sem_iou),
        "topk_margin": float(margin),
        "mean_selected_similarity": float(sim),
        "risk_concentration": float(np.clip(concentration_risk, 0.0, 1.0)),
        "risk_view": float(np.clip(view_risk, 0.0, 1.0)),
        "risk_semantic": float(np.clip(semantic_risk, 0.0, 1.0)),
        "risk_uncertainty": float(np.clip(uncertainty_risk, 0.0, 1.0)),
        "risk_similarity": float(np.clip(similarity_risk, 0.0, 1.0)),
        "risk_aggregate": float(np.clip(aggregate, 0.0, 1.0)),
    }


def risk_feature_vector(features: Dict[str, float]) -> torch.Tensor:
    vals = [
        features.get("spatial_concentration", 0.0),
        features.get("selected_view_share", 0.5),
        features.get("causal_mass_view_share", 0.5),
        features.get("semantic_iou", 1.0),
        features.get("topk_margin", 1.0),
        features.get("mean_selected_similarity", 0.0),
        features.get("risk_uncertainty", 0.0),
        features.get("risk_aggregate", 0.0),
    ]
    return torch.tensor(vals, dtype=torch.float32)


@torch.no_grad()
def evidence_alphas(
    features: Dict[str, float],
    *,
    active_threshold: float = 0.50,
) -> Dict[str, float | bool]:
    """Map evidence risk to module strengths."""
    aggregate = float(features.get("risk_aggregate", 0.0))
    active = aggregate >= float(active_threshold)
    return {
        "active": bool(active),
        "alpha_redundancy": float(features.get("risk_concentration", 0.0) if active else 0.0),
        "alpha_view": float(features.get("risk_view", 0.0) if active else 0.0),
        "alpha_semantic": float(features.get("risk_semantic", 0.0) if active else 0.0),
        "alpha_aggregate": aggregate,
    }


@torch.no_grad()
def evidence_soft_alphas(
    features: Dict[str, float],
    *,
    active_threshold: float = 0.0,
) -> Dict[str, float | bool]:
    """Continuously map evidence risk to safeguard strengths.

    This is the preferred "unified" inference-time risk mode.  Unlike
    :func:`evidence_alphas`, it does not first convert the current frame into a
    hard active/inactive decision.  Every safeguard receives a continuous alpha:

      alpha_m = aggregate_risk * evidence_risk_m

    Tiny alphas can still be ignored later by the selector's
    ``risk_module_active_threshold`` for numerical stability, but the formula is
    shared across all prune rates and all tasks.

    中文说明：
    这个函数用于避免“剪枝率到了某个阈值才启用模块”的拼接感。它把当前
    token 子集的空间集中、视角失衡、语义缺失等证据连续地转成保护强度。
    低风险时 alpha 自然接近 0；高风险时 alpha 自然变大。
    """
    aggregate = float(features.get("risk_aggregate", 0.0))
    aggregate = float(np.clip(aggregate, 0.0, 1.0))
    active = aggregate >= float(active_threshold)
    return {
        "active": bool(active),
        "alpha_redundancy": float(aggregate * np.clip(features.get("risk_concentration", 0.0), 0.0, 1.0)),
        "alpha_view": float(aggregate * np.clip(features.get("risk_view", 0.0), 0.0, 1.0)),
        "alpha_semantic": float(aggregate * np.clip(features.get("risk_semantic", 0.0), 0.0, 1.0)),
        "alpha_aggregate": aggregate,
    }


@torch.no_grad()
def learned_alphas(
    risk_head: RiskHead,
    features: Dict[str, float],
    *,
    device: torch.device | str,
    active_threshold: float = 0.50,
) -> Dict[str, float | bool]:
    x = risk_feature_vector(features).to(device=device).unsqueeze(0)
    y = risk_head(x)[0].detach().float().cpu().numpy()
    aggregate = float(max(y.tolist()))
    return {
        "active": bool(aggregate >= float(active_threshold)),
        "alpha_redundancy": float(y[0]),
        "alpha_view": float(y[1]),
        "alpha_semantic": float(y[2]),
        "alpha_aggregate": aggregate,
    }
