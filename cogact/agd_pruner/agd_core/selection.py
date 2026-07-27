"""Gradient-free token selection for AGD-Pruner.

The selector combines ranker predictions with spatial redundancy reduction and view-adaptive allocation. Single-view policies reduce to Global Top-K with spatial redundancy reduction.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SelectionConfig:
    prune_rate: float = 0.70
    lambda_sp: float = 0.1
    q_min: float = 0.35
    q_max: float = 0.65
    single_view: bool = False


def normalize01(scores: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    if valid_mask is None:
        valid_mask = torch.ones_like(scores, dtype=torch.bool)
    out = torch.zeros_like(scores, dtype=torch.float32)
    idx = torch.where(valid_mask)[0]
    if idx.numel() == 0:
        return out
    vals = scores[idx].float()
    span = vals.max() - vals.min()
    out[idx] = (vals - vals.min()) / span.clamp_min(1e-8)
    return out


def spatial_redundancy_reduction(
    scores: torch.Tensor,
    positions: torch.Tensor,
    camera_ids: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    lambda_sp: float = 0.1,
    sigma: float = 0.18,
) -> torch.Tensor:
    """Reduce local token clustering independently within each camera view."""

    if valid_mask is None:
        valid_mask = torch.ones_like(scores, dtype=torch.bool)
    if camera_ids is None:
        camera_ids = torch.zeros_like(scores, dtype=torch.long)
    adjusted = normalize01(scores, valid_mask)
    for cam in torch.unique(camera_ids[valid_mask]).tolist():
        idx = torch.where(valid_mask & (camera_ids == int(cam)))[0]
        if idx.numel() <= 1:
            continue
        pos = positions[idx].float()
        dist2 = torch.cdist(pos, pos).pow(2)
        density = torch.exp(-dist2 / (2 * sigma * sigma)).mean(dim=1)
        density = normalize01(density)
        adjusted[idx] = adjusted[idx] - float(lambda_sp) * density
    return adjusted


def view_adaptive_allocation(
    scores: torch.Tensor,
    camera_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    total_keep: int,
    q_min: float = 0.35,
    q_max: float = 0.65,
) -> dict[int, int]:
    """Allocate retained-token budget by per-view predicted sensitivity mass."""

    cams = [int(c) for c in torch.unique(camera_ids[valid_mask]).tolist()]
    if not cams:
        return {}
    masses = []
    for cam in cams:
        idx = valid_mask & (camera_ids == cam)
        masses.append(scores[idx].clamp_min(0).sum())
    mass = torch.stack(masses)
    if float(mass.sum()) <= 0:
        frac = torch.full_like(mass, 1.0 / len(cams))
    else:
        frac = mass / mass.sum()
    frac = frac.clamp(float(q_min), float(q_max))
    frac = frac / frac.sum()

    alloc = {cam: int(torch.floor(frac[i] * int(total_keep)).item()) for i, cam in enumerate(cams)}
    for cam in cams:
        if (valid_mask & (camera_ids == cam)).any():
            alloc[cam] = max(1, alloc[cam])
    while sum(alloc.values()) < int(total_keep):
        best = int(torch.argmax(frac).item())
        alloc[cams[best]] += 1
    while sum(alloc.values()) > int(total_keep):
        removable = [cam for cam in cams if alloc[cam] > 1]
        if not removable:
            break
        cam = min(removable, key=lambda c: alloc[c])
        alloc[cam] -= 1
    return alloc


def guarded_select(
    ranker_scores: torch.Tensor,
    positions: torch.Tensor,
    camera_ids: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    config: SelectionConfig,
) -> torch.Tensor:
    """Return a boolean keep mask after AGD token selection."""

    n_tokens = int(ranker_scores.numel())
    if valid_mask is None:
        valid_mask = torch.ones(n_tokens, device=ranker_scores.device, dtype=torch.bool)
    if camera_ids is None:
        camera_ids = torch.zeros(n_tokens, device=ranker_scores.device, dtype=torch.long)
    selectable = torch.where(valid_mask)[0]
    if selectable.numel() == 0:
        return torch.zeros(n_tokens, device=ranker_scores.device, dtype=torch.bool)

    total_keep = max(1, int(round((1.0 - float(config.prune_rate)) * int(selectable.numel()))))
    total_keep = min(total_keep, int(selectable.numel()))
    scores = spatial_redundancy_reduction(
        ranker_scores,
        positions,
        camera_ids,
        valid_mask,
        lambda_sp=config.lambda_sp,
    )
    keep = torch.zeros(n_tokens, device=ranker_scores.device, dtype=torch.bool)
    if config.single_view:
        idx = selectable[scores[selectable].topk(total_keep).indices]
        keep[idx] = True
        return keep

    alloc = view_adaptive_allocation(scores, camera_ids, valid_mask, total_keep, config.q_min, config.q_max)
    for cam, budget in alloc.items():
        idx = torch.where(valid_mask & (camera_ids == int(cam)))[0]
        budget = min(int(budget), int(idx.numel()))
        keep[idx[scores[idx].topk(budget).indices]] = True

    if int(keep.sum()) != total_keep:
        missing = total_keep - int(keep.sum())
        pool = torch.where(valid_mask & ~keep)[0]
        if missing > 0 and pool.numel() > 0:
            keep[pool[scores[pool].topk(min(missing, pool.numel())).indices]] = True
        elif missing < 0:
            chosen = torch.where(keep)[0]
            drop = chosen[scores[chosen].topk(-missing, largest=False).indices]
            keep[drop] = False
    return keep
