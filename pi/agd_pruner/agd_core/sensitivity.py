"""Action-gradient sensitivity utilities for AGD-Pruner.

This module implements the paper's offline sensitivity labels: Self-Action Sensitivity, Expert-Residual Sensitivity, their rank-normalized fusion, and pairwise ranker supervision.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rank_normalize(scores: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Within-frame rank normalization to `[0, 1]`.

    Higher score receives a larger normalized rank. Invalid tokens are assigned
    zero and do not affect the ranking.
    """

    if scores.ndim == 1:
        scores = scores.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    if valid_mask is None:
        valid_mask = torch.ones_like(scores, dtype=torch.bool)
    elif valid_mask.ndim == 1:
        valid_mask = valid_mask.unsqueeze(0)

    out = torch.zeros_like(scores, dtype=torch.float32)
    for b in range(scores.shape[0]):
        idx = torch.where(valid_mask[b])[0]
        if idx.numel() == 0:
            continue
        order = torch.argsort(scores[b, idx], descending=False)
        ranks = torch.empty_like(order, dtype=torch.float32)
        ranks[order] = torch.arange(idx.numel(), device=scores.device, dtype=torch.float32)
        denom = max(int(idx.numel()) - 1, 1)
        out[b, idx] = ranks / denom
    return out.squeeze(0) if squeeze else out


def gradient_norm_scores(loss: torch.Tensor, token_tensor: torch.Tensor) -> torch.Tensor:
    """Compute per-token gradient norms for a scalar action-space objective."""

    grad = torch.autograd.grad(loss, token_tensor, retain_graph=True, create_graph=False)[0]
    return grad.float().flatten(start_dim=-1).norm(dim=-1)


def self_action_loss(action_pred: torch.Tensor) -> torch.Tensor:
    return action_pred.float().pow(2).mean()


def expert_residual_loss(action_pred: torch.Tensor, expert_action: torch.Tensor) -> torch.Tensor:
    return (action_pred.float() - expert_action.float()).pow(2).mean()


def fused_sensitivity(
    self_scores: torch.Tensor,
    residual_scores: torch.Tensor,
    alpha: float = 1.0,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build the fused sensitivity label after within-frame rank normalization."""

    return rank_normalize(self_scores, valid_mask) + float(alpha) * rank_normalize(residual_scores, valid_mask)


def pairwise_ranking_loss(
    pred_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    pairs_per_frame: int = 1024,
    margin: float = 0.1,
) -> torch.Tensor:
    """Match ranker predictions to the fused sensitivity-label ordering."""

    if pred_scores.ndim == 1:
        pred_scores = pred_scores.unsqueeze(0)
        teacher_scores = teacher_scores.unsqueeze(0)
        if valid_mask is not None and valid_mask.ndim == 1:
            valid_mask = valid_mask.unsqueeze(0)
    if valid_mask is None:
        valid_mask = torch.ones_like(pred_scores, dtype=torch.bool)

    losses = []
    for b in range(pred_scores.shape[0]):
        idx = torch.where(valid_mask[b])[0]
        if idx.numel() < 2:
            continue
        a = idx[torch.randint(0, idx.numel(), (pairs_per_frame,), device=pred_scores.device)]
        c = idx[torch.randint(0, idx.numel(), (pairs_per_frame,), device=pred_scores.device)]
        gap = teacher_scores[b, a] - teacher_scores[b, c]
        keep = gap.abs() > 1e-8
        if keep.sum() == 0:
            continue
        sign = gap.sign()
        signed_margin = (pred_scores[b, a] - pred_scores[b, c]) * sign
        losses.append(F.relu(float(margin) - signed_margin[keep]).mean())
    return torch.stack(losses).mean() if losses else pred_scores.sum() * 0.0
