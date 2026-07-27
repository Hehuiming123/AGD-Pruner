"""Conditional lightweight safeguards for action-gradient token pruning.

The key design is deliberately conservative:

1. Start from the original Gate causal Top-K mask.
2. Diagnose whether this mask has a structural risk.
3. Enable a cheap safeguard only for the detected risk.
4. Keep the exact same token budget as the original Gate mask.

This avoids the failure mode of unconditional fusion, where semantic or spatial
priors modify every frame even when the causal selector is already reliable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from causal_pruning.common.anchors import causal_anchor_boosted_scores
from causal_pruning.common.complementary_selector import (
    ComplementarySelectorConfig,
    ComplementarySelectorState,
    complementary_select_mask,
    mean_pairwise_cosine,
    redundancy_select_indices,
)
from causal_pruning.common.masks import topk_mask


@dataclass
class ConditionalSafeguardConfig:
    """Thresholds and strengths for conditional safeguards."""

    enable_spatial_nms: bool = True
    enable_view_safeguard: bool = True
    enable_semantic_anchor: bool = True

    # The safeguards are intended for high-risk compression.  At lower pruning
    # rates the causal Gate is already strong, so the safest behavior is to
    # return the original Gate mask.
    min_prune_rate_for_safeguard: float = 0.50
    min_prune_rate_for_semantic: float = 0.90

    # Preserve the original per-camera token budget by default.  This fixes the
    # main failure mode we observed on LIBERO-Spatial: score-mass based view
    # reallocation can move too many tokens from one view to the other, hurting
    # geometry-sensitive tasks.  View statistics are still diagnosed, but budget
    # reallocation is opt-in.
    preserve_camera_budget: bool = False
    enable_view_reallocation: bool = True

    # Trigger spatial safeguard when many selected tokens collapse into one
    # coarse spatial bin within a camera.
    spatial_bin_grid: int = 4
    spatial_concentration_threshold: float = 0.35

    # Trigger view safeguard when sensitivity mass strongly favors one view.
    view_mass_low: float = 0.25
    view_mass_high: float = 0.75
    min_view_budget_share: float = 0.45
    max_view_budget_share: float = 0.55

    # Trigger semantic safeguard only if causal Top-K has low overlap with
    # instruction-aligned semantic anchors.
    semantic_anchor_ratio: float = 0.08
    semantic_iou_threshold: float = 0.12
    semantic_bonus: float = 0.015

    # Cheap redundancy selector used when spatial risk is triggered.
    redundancy_mode: str = "spatial_nms"
    lambda_redundancy: float = 0.04
    candidate_ratio: float = 2.0
    density_top_r: int = 8
    spatial_sigma: float = 0.10

    normalize_scores: bool = True


def _normalize01(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return x
    lo = float(x.min())
    hi = float(x.max())
    if hi - lo < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def _topk_local(scores: np.ndarray, k: int) -> np.ndarray:
    k = max(0, min(int(k), int(scores.size)))
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    return np.argpartition(-scores, k - 1)[:k].astype(np.int64)


def _per_camera_groups(cam_ids: np.ndarray, n: int) -> list[np.ndarray]:
    cam_ids = np.asarray(cam_ids).reshape(-1)
    if cam_ids.size != n:
        return [np.arange(n, dtype=np.int64)]
    return [np.where(cam_ids == cam)[0].astype(np.int64) for cam in sorted(set(cam_ids.tolist()))]


def _spatial_concentration(mask: np.ndarray, cam_ids: np.ndarray, positions: np.ndarray, grid: int) -> float:
    """Maximum selected-token fraction in any coarse bin, averaged over cameras."""
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    pos = np.asarray(positions, dtype=np.float32).reshape(mask.size, -1)
    if pos.shape[1] < 2 or not mask.any():
        return 0.0
    vals = []
    for idx in _per_camera_groups(cam_ids, mask.size):
        sel = idx[mask[idx]]
        if sel.size <= 1:
            continue
        xy = np.clip(pos[sel, :2], 0.0, 0.999999)
        bins = np.floor(xy * int(grid)).astype(np.int64)
        flat = bins[:, 0] * int(grid) + bins[:, 1]
        counts = np.bincount(flat, minlength=int(grid) * int(grid))
        vals.append(float(counts.max() / max(1, sel.size)))
    return float(max(vals)) if vals else 0.0


def _view_mass_ratio(scores: np.ndarray, cam_ids: np.ndarray) -> dict[str, float]:
    scores = _normalize01(scores)
    groups = _per_camera_groups(cam_ids, scores.size)
    masses = []
    for idx in groups:
        masses.append(float(np.maximum(scores[idx], 0.0).sum()))
    total = sum(masses)
    if total <= 1e-8:
        return {str(i): 1.0 / max(1, len(masses)) for i in range(len(masses))}
    return {str(i): float(m / total) for i, m in enumerate(masses)}


def _semantic_iou(
    causal_scores: np.ndarray,
    semantic_scores: np.ndarray | None,
    keep_ratio: float,
    cam_ids: np.ndarray,
    semantic_anchor_ratio: float,
) -> tuple[float, bool]:
    if semantic_scores is None or float(semantic_anchor_ratio) <= 0.0:
        return 1.0, False
    causal = _normalize01(causal_scores)
    sem = _normalize01(semantic_scores)[: causal.size]
    ious = []
    any_anchor = False
    for idx in _per_camera_groups(cam_ids, causal.size):
        if idx.size == 0:
            continue
        k = max(1, min(idx.size, int(round(idx.size * float(keep_ratio)))))
        kk = max(1, min(k, int(round(k * float(semantic_anchor_ratio)))))
        causal_ref = set(_topk_local(causal[idx], k).tolist())
        sem_ref = set(_topk_local(sem[idx], kk).tolist())
        if sem_ref:
            any_anchor = True
        union = len(causal_ref | sem_ref)
        ious.append(len(causal_ref & sem_ref) / max(1, union))
    if not ious:
        return 1.0, False
    return float(np.mean(ious)), any_anchor


def _preserve_camera_budget_select(
    token_features: torch.Tensor,
    scores_np: np.ndarray,
    keep_ratio: float,
    cam_np: np.ndarray,
    pos_np: np.ndarray,
    *,
    use_spatial_redundancy: bool,
    config: ConditionalSafeguardConfig,
) -> tuple[np.ndarray, dict]:
    """Select tokens while keeping the original Gate per-camera budgets.

    This is the conservative conditional path.  It can change which tokens are
    selected inside each camera, but it cannot move budget across cameras.
    """
    device = token_features.device
    n = int(token_features.shape[0])
    causal_mask = topk_mask(scores_np, keep_ratio, cam_np, per_camera=True)
    mask_t = torch.zeros(n, dtype=torch.bool, device=device)
    scores_t = torch.as_tensor(scores_np, device=device, dtype=torch.float32)
    pos_t = torch.as_tensor(pos_np, device=device, dtype=torch.float32)
    budgets = {}
    for group_id, idx_np in enumerate(_per_camera_groups(cam_np, n)):
        if idx_np.size == 0:
            continue
        k = int(causal_mask[idx_np].sum())
        budgets[str(group_id)] = k
        if k <= 0:
            continue
        idx_t = torch.as_tensor(idx_np, device=device, dtype=torch.long)
        if use_spatial_redundancy:
            local_sel = redundancy_select_indices(
                token_features[idx_t],
                scores_t[idx_t],
                k,
                positions=pos_t[idx_t],
                mode=str(config.redundancy_mode),
                lambda_redundancy=float(config.lambda_redundancy),
                candidate_ratio=float(config.candidate_ratio),
                density_top_r=int(config.density_top_r),
                spatial_sigma=float(config.spatial_sigma),
            )
            mask_t[idx_t[local_sel]] = True
        else:
            local = _topk_local(scores_np[idx_np], k)
            mask_t[idx_t[torch.as_tensor(local, device=device, dtype=torch.long)]] = True
    return mask_t.detach().cpu().numpy().astype(bool), {
        "kept_tokens": int(mask_t.sum().item()),
        "budget": int(mask_t.sum().item()),
        "view_budgets": budgets,
        "mean_selected_similarity": mean_pairwise_cosine(token_features, mask_t),
        "enable_redundancy": bool(use_spatial_redundancy),
        "redundancy_mode": str(config.redundancy_mode) if use_spatial_redundancy else "none",
        "enable_view_complement": False,
        "preserve_camera_budget": True,
    }


def conditional_safeguard_mask(
    token_features: torch.Tensor,
    causal_scores,
    keep_ratio: float,
    cam_ids,
    *,
    positions: torch.Tensor | np.ndarray,
    semantic_scores: np.ndarray | None = None,
    state: ComplementarySelectorState | None = None,
    reset: bool = False,
    config: ConditionalSafeguardConfig | None = None,
) -> tuple[np.ndarray, dict]:
    """Return exact-budget mask with conditional safeguards.

    If no risk is detected, this returns the same per-camera Gate Top-K as the
    current V1-new baseline.
    """
    config = config or ConditionalSafeguardConfig()
    if token_features.dim() == 3:
        token_features = token_features[0]
    device = token_features.device
    n = int(token_features.shape[0])
    scores_np = np.asarray(causal_scores.detach().cpu().numpy() if isinstance(causal_scores, torch.Tensor) else causal_scores, dtype=np.float32).reshape(-1)[:n]
    cam_np = np.asarray(cam_ids.detach().cpu().numpy() if isinstance(cam_ids, torch.Tensor) else cam_ids).reshape(-1)[:n]
    pos_np = np.asarray(positions.detach().cpu().numpy() if isinstance(positions, torch.Tensor) else positions, dtype=np.float32).reshape(n, -1)

    causal_mask = topk_mask(scores_np, keep_ratio, cam_np, per_camera=True)
    prune_rate = 1.0 - float(keep_ratio)
    high_prune = prune_rate + 1e-8 >= float(config.min_prune_rate_for_safeguard)
    concentration = _spatial_concentration(causal_mask, cam_np, pos_np, int(config.spatial_bin_grid))
    view_ratios = _view_mass_ratio(scores_np, cam_np)
    sem_iou, has_sem = _semantic_iou(
        scores_np,
        semantic_scores,
        keep_ratio,
        cam_np,
        float(config.semantic_anchor_ratio),
    )

    trigger_spatial = bool(
        high_prune
        and config.enable_spatial_nms
        and concentration > float(config.spatial_concentration_threshold)
    )
    view_risk = bool(
        config.enable_view_safeguard
        and any(v < float(config.view_mass_low) or v > float(config.view_mass_high) for v in view_ratios.values())
    )
    trigger_semantic = bool(
        prune_rate + 1e-8 >= float(config.min_prune_rate_for_semantic)
        and config.enable_semantic_anchor
        and has_sem
        and sem_iou < float(config.semantic_iou_threshold)
    )
    trigger_view = bool(
        high_prune
        and config.enable_view_reallocation
        and not config.preserve_camera_budget
        and (view_risk or trigger_spatial or trigger_semantic)
    )

    info = {
        "conditional": True,
        "trigger_spatial": trigger_spatial,
        "trigger_view": trigger_view,
        "trigger_semantic": trigger_semantic,
        "view_risk": view_risk,
        "high_prune": high_prune,
        "prune_rate": prune_rate,
        "spatial_concentration": concentration,
        "semantic_iou": sem_iou,
        "view_mass_ratios": view_ratios,
        "preserve_camera_budget": bool(config.preserve_camera_budget),
    }
    if not (trigger_spatial or trigger_view or trigger_semantic):
        info.update({"kept_tokens": int(causal_mask.sum()), "budget": int(causal_mask.sum())})
        return causal_mask, info

    # Start from causal scores.  Semantic only contributes when its low-IoU
    # trigger fires; otherwise it has zero effect.
    score_for_selection = _normalize01(scores_np) if config.normalize_scores else scores_np.copy()
    anchor_counts = {"semantic": 0, "motion": 0, "geometric": 0}
    if trigger_semantic:
        score_for_selection, anchor_counts = causal_anchor_boosted_scores(
            score_for_selection,
            keep_ratio,
            cam_np,
            semantic_scores=semantic_scores,
            semantic_ratio=float(config.semantic_anchor_ratio),
            semantic_bonus=float(config.semantic_bonus),
            semantic_iou_threshold=float(config.semantic_iou_threshold),
            per_camera=True,
        )

    if config.preserve_camera_budget:
        mask, local_info = _preserve_camera_budget_select(
            token_features,
            score_for_selection,
            keep_ratio,
            cam_np,
            pos_np,
            use_spatial_redundancy=trigger_spatial,
            config=config,
        )
        info.update(local_info)
        info["anchor_counts"] = anchor_counts
        return mask, info

    comp_cfg = ComplementarySelectorConfig(
        enable_redundancy=trigger_spatial,
        enable_view_complement=trigger_view,
        enable_temporal_memory=False,
        redundancy_mode=str(config.redundancy_mode),
        candidate_ratio=float(config.candidate_ratio),
        lambda_redundancy=float(config.lambda_redundancy),
        density_top_r=int(config.density_top_r),
        spatial_sigma=float(config.spatial_sigma),
        lambda_view=0.0,
        min_tokens_per_view=-1,
        min_view_budget_share=float(config.min_view_budget_share),
        max_view_budget_share=float(config.max_view_budget_share),
        normalize_scores=False,
    )
    mask, comp_info = complementary_select_mask(
        token_features,
        torch.as_tensor(score_for_selection, device=device, dtype=torch.float32),
        keep_ratio,
        torch.as_tensor(cam_np, device=device, dtype=torch.long),
        positions=torch.as_tensor(pos_np, device=device, dtype=torch.float32),
        state=state,
        reset=reset,
        config=comp_cfg,
    )
    info.update(comp_info)
    info["anchor_counts"] = anchor_counts
    return mask, info
