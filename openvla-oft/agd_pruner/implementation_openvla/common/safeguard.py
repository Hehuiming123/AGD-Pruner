"""Lightweight learned safeguard controller for OpenVLA-OFT pruning.

The Gate learns token-level action-gradient ranking.  This module learns a
low-dimensional controller over the selector: view budget, tail repair, and
spatial redundancy-reduction strength.  It is trained from cached Gate features without
changing the V3Mix token labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import torch
import torch.nn as nn

from causal_pruning.common.masks import per_view_adaptive_mask, target_keep_count, topk_mask, view_adaptive_mask
from causal_pruning.common.risk import (
    EvidenceRiskConfig,
    risk_feature_dict,
    risk_feature_vector,
    selected_view_share,
    spatial_concentration,
)


@dataclass
class SafeguardHeadConfig:
    input_dim: int = 18
    hidden_dim: int = 64
    dropout: float = 0.05
    output_dim: int = 3
    model_type: str = "OpenVLASafeguardHead"


class SafeguardHead(nn.Module):
    """Tiny budget-conditioned controller.

    Outputs are sigmoid values:
      [wrist_view_share, repair_ratio_norm, diversity_strength]

    The actual online selector can map these values to bounded view budgets and
    tail repair strengths.  Training is deliberately independent from the VLA
    backbone; expensive action-MSE oracle labels can be added later without
    changing the checkpoint format.
    """

    def __init__(self, config: SafeguardHeadConfig):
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


def save_safeguard_head(path: str | Path, model: SafeguardHead, optimizer=None, extra: Optional[Dict] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "openvla_oft_safeguard_head_checkpoint",
        "config": asdict(model.config),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_safeguard_head(path: str | Path, device="cuda") -> tuple[SafeguardHead, Dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = SafeguardHead(SafeguardHeadConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def _parse_float_list(values: str | Iterable[float]) -> list[float]:
    if isinstance(values, str):
        return [float(x) for x in values.replace(",", " ").split() if x.strip()]
    return [float(x) for x in values]


def _normalize01_np(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if values.size == 0:
        return values
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - lo) / (hi - lo)).astype(np.float32)


def _base_mask(
    scores: np.ndarray,
    keep: float,
    cam_ids: np.ndarray,
    *,
    policy: str,
    min_share: float,
    max_share: float,
) -> np.ndarray:
    policy = str(policy).lower()
    if policy == "per_view_adaptive":
        return per_view_adaptive_mask(scores, keep, cam_ids, min_budget_share=min_share, max_budget_share=max_share)
    if policy == "view_adaptive":
        return view_adaptive_mask(scores, keep, cam_ids, min_budget_share=min_share, max_budget_share=max_share)
    if policy == "global_topk":
        return topk_mask(scores, keep, cam_ids, per_camera=False)
    return topk_mask(scores, keep, cam_ids, per_camera=True)


def _teacher_mask_for_keep(
    teacher_scores: np.ndarray,
    subset_teacher: Optional[np.ndarray],
    subset_keep_ratios: Optional[np.ndarray],
    keep: float,
    cam_ids: np.ndarray,
) -> np.ndarray:
    if subset_teacher is not None and subset_keep_ratios is not None and subset_teacher.size:
        keep_arr = np.asarray(subset_keep_ratios, dtype=np.float32).reshape(-1)
        if keep_arr.size:
            ri = int(np.argmin(np.abs(keep_arr - float(keep))))
            if abs(float(keep_arr[ri]) - float(keep)) <= 1e-4:
                sub = np.asarray(subset_teacher[ri], dtype=np.float32).reshape(-1) > 0.5
                if sub.size == teacher_scores.size and sub.any():
                    return sub
    return topk_mask(teacher_scores, keep, cam_ids, per_camera=True)


def _wrist_share(mask: np.ndarray, cam_ids: np.ndarray) -> float:
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    cam_ids = np.asarray(cam_ids).reshape(-1)[: mask.size]
    if not mask.any() or cam_ids.size != mask.size:
        return 0.5
    wrist = int(np.max(cam_ids))
    return float(mask[cam_ids == wrist].sum() / max(1, int(mask.sum())))


def _state_features(state: torch.Tensor | np.ndarray, dim: int = 8) -> list[float]:
    arr = np.asarray(state, dtype=np.float32).reshape(-1)
    if arr.size < dim:
        arr = np.pad(arr, (0, dim - arr.size))
    arr = arr[:dim]
    # Keep proprio features bounded for the tiny controller.
    return np.tanh(arr).astype(np.float32).tolist()


def build_safeguard_supervision(
    logits: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    *,
    keep_ratios: str | Iterable[float],
    use_fixed_keep_ratios: bool = True,
    random_keep_count: int = 1,
    random_keep_min: float = 0.10,
    random_keep_max: float = 0.70,
    base_policy: str = "per_view_adaptive",
    min_budget_share: float = 0.40,
    max_budget_share: float = 0.60,
    max_repair_ratio: float = 0.18,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create lightweight safeguard rows from one Gate batch.

    The targets are proxy-oracle controller parameters derived from the cached
    teacher/subset-teacher masks.  This does not alter the causal labels; it
    only teaches a selector controller how the fixed-budget mask should be
    adjusted under different budget conditions.
    """

    keep_values = _parse_float_list(keep_ratios) if bool(use_fixed_keep_ratios) else []
    if random_keep_count > 0:
        rng = np.random.default_rng(int(seed))
        keep_values.extend(rng.uniform(float(random_keep_min), float(random_keep_max), int(random_keep_count)).tolist())
    keep_values = [float(np.clip(k, 0.02, 0.98)) for k in keep_values]
    if not keep_values:
        return torch.zeros((0, SafeguardHeadConfig.input_dim)), torch.zeros((0, 3))

    logits_cpu = logits.detach().float().cpu()
    token_cpu = batch["token_feat"].detach().float().cpu()
    instr_cpu = batch["instr_embed"].detach().float().cpu()
    cam_cpu = batch["cam_id"].detach().cpu()
    pos_cpu = batch["pos"].detach().cpu()
    state_cpu = batch["state"].detach().float().cpu()
    teacher_cpu = batch["teacher"].detach().float().cpu()
    subset_cpu = batch.get("subset_teacher")
    subset_cpu = subset_cpu.detach().float().cpu() if subset_cpu is not None else None
    subset_keep = batch.get("subset_keep_ratios")
    subset_keep_cpu = subset_keep.detach().float().cpu().numpy() if subset_keep is not None else None

    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    cfg = EvidenceRiskConfig(active_threshold=0.0)
    bsz = int(logits_cpu.shape[0])
    for b in range(bsz):
        scores = logits_cpu[b].numpy()
        teacher = teacher_cpu[b].numpy()
        cam_np = cam_cpu[b].numpy()
        pos_np = pos_cpu[b].numpy()
        feat = token_cpu[b]
        instr = torch.nn.functional.normalize(instr_cpu[b], dim=-1)
        feat_norm = torch.nn.functional.normalize(feat, dim=-1)
        semantic_scores = (feat_norm @ instr).numpy()
        sub_np = subset_cpu[b].numpy() if subset_cpu is not None else None
        for keep in keep_values:
            base = _base_mask(
                scores,
                keep,
                cam_np,
                policy=base_policy,
                min_share=min_budget_share,
                max_share=max_budget_share,
            )
            oracle = _teacher_mask_for_keep(teacher, sub_np, subset_keep_cpu, keep, cam_np)
            if oracle.size != base.size or not oracle.any():
                continue
            risk_features = risk_feature_dict(
                scores,
                base,
                cam_np,
                pos_np,
                semantic_scores=semantic_scores,
                token_features=feat,
                config=cfg,
            )
            rv = risk_feature_vector(risk_features).tolist()
            prune_rate = 1.0 - float(keep)
            state_vec = _state_features(state_cpu[b].numpy(), dim=8)
            xs.append(torch.tensor(rv + [float(keep), float(prune_rate)] + state_vec, dtype=torch.float32))

            k = max(1, int(base.sum()))
            add_frac = float(np.logical_and(oracle, ~base).sum() / k)
            repair_target = float(np.clip(add_frac / max(1e-6, float(max_repair_ratio)), 0.0, 1.0))
            base_conc = spatial_concentration(base, cam_np, pos_np, grid=4)
            oracle_conc = spatial_concentration(oracle, cam_np, pos_np, grid=4)
            # High if the current selected set is too concentrated compared
            # with the teacher/subset oracle; still nonzero when base itself is
            # heavily concentrated at high prune rates.
            diversity_target = float(np.clip(0.65 * max(0.0, base_conc - oracle_conc) / 0.35 + 0.35 * base_conc, 0.0, 1.0))
            ys.append(
                torch.tensor(
                    [
                        float(np.clip(_wrist_share(oracle, cam_np), 0.0, 1.0)),
                        repair_target,
                        diversity_target,
                    ],
                    dtype=torch.float32,
                )
            )
    if not xs:
        return torch.zeros((0, SafeguardHeadConfig.input_dim)), torch.zeros((0, 3))
    return torch.stack(xs, dim=0), torch.stack(ys, dim=0)


def safeguard_loss(pred: torch.Tensor, target: torch.Tensor, *, view_weight: float = 1.0, repair_weight: float = 1.0, diversity_weight: float = 0.7) -> torch.Tensor:
    if pred.numel() == 0 or target.numel() == 0:
        return pred.sum() * 0.0
    weights = torch.tensor([view_weight, repair_weight, diversity_weight], dtype=pred.dtype, device=pred.device)
    return ((pred - target.to(device=pred.device, dtype=pred.dtype)).pow(2) * weights).mean()
