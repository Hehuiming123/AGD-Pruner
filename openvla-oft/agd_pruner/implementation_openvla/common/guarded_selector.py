"""V1.5 guarded action-gradient token selection.

This module implements a conservative inference-time upgrade over the
V1-new Gate top-k baseline.  It does not train another model and it never
changes the total token budget.  The selector only changes which visual tokens
are kept before the LLM forward.

中文说明：
V1.5 的目标不是重新发明一个剪枝器，而是在 V1-new Gate 已经很强的前提下，
只在高剪枝率/高风险情况下做轻量修正：

1. Gate causal score 仍然是主排序信号。
2. 总保留 token 数 K 与原始 Gate 完全一致。
3. 视角预算可以在安全区间内动态流动，避免固定 50/50 太死，也避免纯全局 top-k 视角塌缩。
4. 如果 causal top-k 在空间上过度集中，才启用轻量 spatial_nms/density 去冗余。
5. 如果 semantic anchors 与 causal keep 的 IoU 很低，才给极小比例语义目标 token 加保护分。

换句话说：
低风险时，它几乎等价于 V1-new Gate；
高风险时，它做“有边界、有预算、不抢主导权”的 safeguard。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from causal_pruning.common.complementary_selector import (
    ComplementarySelectorState,
    mean_pairwise_cosine,
    redundancy_select_indices,
    temporal_memory_bonus,
)
from causal_pruning.common.masks import per_view_adaptive_mask, target_keep_count, topk_mask, view_adaptive_mask
from causal_pruning.common.risk import (
    EvidenceRiskConfig,
    evidence_alphas,
    evidence_soft_alphas,
    learned_alphas,
    risk_feature_dict,
    RiskHead,
)


@dataclass
class GuardedSelectorConfig:
    """Hyperparameters for V1.5 guarded selector.

    The defaults are intentionally conservative.  Online scripts can override
    them, but the recommended first setting is:

    prune50: mostly Gate behavior
    prune70/90: bounded view + conditional spatial redundancy + tiny semantic
    """

    # Only start safeguards at high pruning by default.
    min_prune_rate_for_guard: float = 0.70
    min_prune_rate_for_semantic: float = 0.70

    # Bounded view allocation.  With two cameras, [0.40, 0.60] means each
    # camera receives 40%-60% of the final fixed K, decided by sensitivity mass.
    enable_view_budget: bool = True
    view_min_budget_share: float = 0.40
    view_max_budget_share: float = 0.60

    # Spatial redundancy safeguard.  It is triggered only if selected tokens
    # collapse into one coarse spatial bin or become feature-redundant.
    enable_redundancy: bool = True
    spatial_bin_grid: int = 4
    spatial_concentration_threshold: float = 0.25
    feature_similarity_threshold: float = 0.35
    redundancy_mode: str = "spatial_nms"
    lambda_redundancy: float = 0.04
    candidate_ratio: float = 1.5
    density_top_r: int = 8
    spatial_sigma: float = 0.10

    # Semantic rescue.  This is a tiny score bonus, not a replacement for
    # causal ranking.  It fires only when semantic anchors are poorly covered.
    enable_semantic_rescue: bool = True
    semantic_anchor_ratio: float = 0.05
    semantic_iou_threshold: float = 0.25
    semantic_bonus: float = 0.02

    # Conditional temporal causal memory.  It only adds a score bonus under the
    # fixed K budget, and is primarily meant for high-prune long-horizon suites.
    enable_temporal_memory: bool = False
    temporal_iou_threshold: float = 0.55
    lambda_memory: float = 0.10
    memory_decay: float = 0.80
    memory_neighbor_radius: float = 0.08

    normalize_scores: bool = True

    # Base budget used before safeguard modules fire.
    #
    # per_camera:
    #   Original V1-new behavior.  Each camera keeps the same ratio.
    # view_adaptive:
    #   Gate-view behavior.  The total K is unchanged, but each camera receives
    #   a bounded budget according to the current causal-score mass.  When this
    #   is used together with enable_view_budget=False, the guarded selector
    #   becomes:
    #       gate_view budget + intra-view redundancy/semantic/temporal repair.
    # per_view_adaptive:
    #   First ranks tokens inside each view, then lets a bounded amount of
    #   budget move across views using per-view-normalized top-token mass.  This
    #   avoids raw score-scale mismatch between agent/wrist views while still
    #   retaining dynamic budget allocation.
    base_budget_policy: str = "per_camera"

    # Risk activation mode:
    #   prune_rate: legacy behavior, safeguards only considered above a prune threshold.
    #   evidence:   hard evidence gate; current-frame evidence decides active/inactive.
    #   evidence_soft: continuous evidence alphas; no hard active switch.
    #   learned:    a tiny RiskHead predicts safeguard strengths from the same evidence.
    risk_mode: str = "prune_rate"
    risk_active_threshold: float = 0.50
    risk_score_margin_threshold: float = 0.08
    risk_weight_concentration: float = 1.0
    risk_weight_view: float = 1.0
    risk_weight_semantic: float = 1.0
    risk_weight_uncertainty: float = 0.5
    risk_weight_similarity: float = 0.5
    risk_bias: float = -0.8
    risk_temperature: float = 4.0

    # Conservative budget-pressure damping.
    #
    # Evidence / RiskHead alphas are multiplied by
    #   pressure = clip(prune_rate / risk_prune_reference, 0, 1) ** risk_prune_power
    #
    # This makes the selector nearly identical to V1-new Gate at low pruning
    # rates, while still allowing safeguards to intervene at high compression.
    # It is a continuous pressure factor, not a hard prune-rate switch.
    risk_scale_by_prune: bool = False
    risk_prune_reference: float = 0.70
    risk_prune_power: float = 2.0

    # A module is considered active only when its scaled alpha is meaningful.
    # This prevents tiny evidence noise from changing the token subset.
    risk_module_active_threshold: float = 0.20

    # Causal-preserving tail repair.
    #
    # When enabled, the safeguard first computes a desired repaired subset, but
    # it is not allowed to freely replace the whole causal Top-K.  The highest
    # causal-score seed tokens are locked, and only a small tail budget can be
    # swapped.  This keeps prune10/30/50 close to the strong V1-new Gate while
    # still allowing meaningful repair under high budget pressure.
    enable_tail_repair: bool = False
    tail_seed_ratio_low: float = 0.95
    tail_seed_ratio_high: float = 0.70
    tail_max_replace_low: float = 0.02
    tail_max_replace_high: float = 0.15

    # Hybrid tail repair.
    #
    # This is the conservative combination designed after the prune70/prune90
    # ablations:
    #   - first build a stable evidence-soft subset as the base set;
    #   - then build a learned-risk subset as a repair proposal;
    #   - finally lock high-causal-score base seeds and only replace a small
    #     low-score tail.  Total K never changes.
    #
    # It lets V3mix+evidence_soft keep its strong prune70 behavior, while
    # borrowing the RiskHead/ACSD-style redundancy rescue that helped prune90.
    enable_hybrid_tail_repair: bool = False
    hybrid_tail_seed_ratio_low: float = 0.98
    hybrid_tail_seed_ratio_high: float = 0.82
    hybrid_tail_max_replace_low: float = 0.01
    hybrid_tail_max_replace_high: float = 0.10

    # Structure-context repair.
    #
    # This is a deliberately low-latency, no-extra-training protection rule
    # for high-prune failures observed on container / articulated-object /
    # multi-object tasks.  It keeps the stage-aware Gate as the primary ranking
    # signal, locks high-causal-score seeds, and lets only a small low-score
    # tail be replaced by spatial neighbors around those seeds.  The intent is
    # to preserve local structure such as mug rims, basket/drawer/microwave
    # boundaries, handles, and gripper-contact context at P90 without invoking
    # a learned RiskHead or heavy semantic machinery.
    enable_structure_repair: bool = False
    structure_min_prune_rate: float = 0.85
    structure_seed_ratio_low: float = 0.92
    structure_seed_ratio_high: float = 0.74
    structure_max_replace_low: float = 0.04
    structure_max_replace_high: float = 0.18
    structure_neighbor_radius: int = 1
    structure_seed_top_ratio: float = 0.45
    structure_context_weight: float = 0.55
    structure_score_weight: float = 0.45

    # Phase-confidence repair.
    #
    # A lower-latency alternative to learned RiskHead for high-prune online
    # control.  It still uses the stage-aware Gate as the only learned ranking
    # signal.  The extra logic is purely rule-based:
    #   - infer a coarse manipulation phase from cheap proprio/action-state
    #     dynamics in the HTTP server;
    #   - adapt view budgets, giving the wrist view more budget during contact
    #     and placement phases;
    #   - use score confidence to decide whether to add local structure context
    #     around trusted high-score seeds, or instead preserve spatial redundancy reduction
    #     inside the high-score candidate pool.
    enable_phase_confidence_repair: bool = False
    phase_min_prune_rate: float = 0.85
    phase_conf_low_threshold: float = 0.42
    phase_conf_high_threshold: float = 0.62
    phase_diversity_grid: int = 4
    phase_candidate_pool_ratio: float = 3.0
    phase_diversity_replace_low: float = 0.04
    phase_diversity_replace_high: float = 0.18
    phase_wrist_cam_id: int = -1
    phase_wrist_min_approach: float = 0.40
    phase_wrist_min_grasp: float = 0.55
    phase_wrist_min_transport: float = 0.48
    phase_wrist_min_place: float = 0.46
    phase_wrist_max: float = 0.68


def _normalize01(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return x
    lo = float(x.min())
    hi = float(x.max())
    if hi - lo < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def _normalize01_per_group(x: np.ndarray, cam_ids: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    out = np.zeros_like(x, dtype=np.float32)
    for _, idx in _groups(cam_ids, int(x.size)):
        out[idx] = _normalize01(x[idx])
    return out


def _topk_local(scores: np.ndarray, k: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    k = max(0, min(int(k), int(scores.size)))
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    if k >= scores.size:
        return np.arange(scores.size, dtype=np.int64)
    return np.argpartition(-scores, k - 1)[:k].astype(np.int64)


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


def _spatial_concentration(mask: np.ndarray, cam_ids: np.ndarray, positions: np.ndarray, grid: int) -> float:
    """Return the worst selected-token coarse-bin concentration over cameras."""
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


def _semantic_iou_and_boost(
    scores: np.ndarray,
    semantic_scores: np.ndarray | None,
    cam_ids: np.ndarray,
    budgets: dict[int, int],
    *,
    semantic_anchor_ratio: float,
    semantic_iou_threshold: float,
    semantic_bonus: float,
) -> tuple[np.ndarray, float, bool, dict[str, int]]:
    """Conditionally add a tiny bonus to semantic anchors.

    The bonus is applied only when semantic top anchors have low IoU with the
    current causal/bounded keep set.  This keeps semantic as a rescue signal.
    """
    if semantic_scores is None or semantic_anchor_ratio <= 0.0:
        return scores, 1.0, False, {"semantic": 0}

    sem = _normalize01(semantic_scores)[: scores.size]
    boosted = scores.copy()
    ious: list[float] = []
    anchor_count = 0
    anchor_indices: list[int] = []
    for cam, idx in _groups(cam_ids, scores.size):
        k = int(budgets.get(int(cam), 0))
        if idx.size == 0 or k <= 0:
            continue
        causal_local = set(_topk_local(scores[idx], k).tolist())
        kk = max(1, min(k, int(round(k * float(semantic_anchor_ratio)))))
        sem_local = set(_topk_local(sem[idx], kk).tolist())
        union = len(causal_local | sem_local)
        ious.append(len(causal_local & sem_local) / max(1, union))
        for j in sem_local:
            anchor_indices.append(int(idx[int(j)]))
    semantic_iou = float(np.mean(ious)) if ious else 1.0
    trigger = bool(semantic_iou < float(semantic_iou_threshold) and anchor_indices)
    if trigger:
        anchor_count = len(set(anchor_indices))
        boosted[np.asarray(anchor_indices, dtype=np.int64)] += float(semantic_bonus)
    return boosted, semantic_iou, trigger, {"semantic": int(anchor_count)}


def _bounded_view_budgets(
    scores: np.ndarray,
    cam_ids: np.ndarray,
    total_k: int,
    *,
    min_share: float,
    max_share: float,
) -> dict[int, int]:
    """Allocate fixed total budget by sensitivity mass with per-view bounds."""
    groups = _groups(cam_ids, scores.size)
    if len(groups) <= 1:
        return {groups[0][0]: int(total_k)}

    min_share = float(np.clip(min_share, 0.0, 1.0))
    max_share = float(np.clip(max_share, min_share, 1.0))
    floors = {cam: min(idx.size, int(np.floor(total_k * min_share))) for cam, idx in groups}
    caps = {cam: min(idx.size, max(floors[cam], int(np.ceil(total_k * max_share)))) for cam, idx in groups}
    if sum(floors.values()) > total_k:
        # Infeasible floor: fall back to equal split, then distribute remainders
        # by per-view max score.  This keeps exact K under all settings.
        base = total_k // len(groups)
        rem = total_k - base * len(groups)
        floors = {cam: min(idx.size, base) for cam, idx in groups}
        order = sorted(groups, key=lambda x: float(scores[x[1]].max()) if x[1].size else -np.inf, reverse=True)
        for cam, idx in order[:rem]:
            if floors[cam] < idx.size:
                floors[cam] += 1
        caps = {cam: idx.size for cam, idx in groups}
    if sum(caps.values()) < total_k:
        caps = {cam: idx.size for cam, idx in groups}

    budgets = dict(floors)
    remaining = int(total_k - sum(budgets.values()))
    if remaining <= 0:
        return budgets

    masses = {}
    for cam, idx in groups:
        if budgets[cam] >= caps[cam]:
            masses[cam] = 0.0
        else:
            masses[cam] = float(np.maximum(scores[idx], 0.0).sum())
    total_mass = float(sum(masses.values()))
    raw = {
        cam: (remaining / max(1, len(groups))) if total_mass <= 1e-8 else remaining * masses[cam] / total_mass
        for cam, _ in groups
    }
    for cam, _ in groups:
        add = max(0, min(caps[cam] - budgets[cam], int(np.floor(raw[cam]))))
        budgets[cam] += add
    left = int(total_k - sum(budgets.values()))
    order = sorted([cam for cam, _ in groups], key=lambda c: raw[c] - np.floor(raw[c]), reverse=True)
    while left > 0:
        progressed = False
        for cam in order:
            if budgets[cam] < caps[cam]:
                budgets[cam] += 1
                left -= 1
                progressed = True
                if left <= 0:
                    break
        if not progressed:
            break
    return budgets


def _select_with_budgets(
    token_features: torch.Tensor,
    scores: np.ndarray,
    cam_ids: np.ndarray,
    positions: np.ndarray,
    budgets: dict[int, int],
    *,
    use_redundancy: bool,
    config: GuardedSelectorConfig,
) -> tuple[np.ndarray, dict]:
    """Select exact budget inside each camera."""
    if token_features.dim() == 3:
        token_features = token_features[0]
    device = token_features.device
    n = int(token_features.shape[0])
    mask_t = torch.zeros(n, dtype=torch.bool, device=device)
    score_t = torch.as_tensor(scores, dtype=torch.float32, device=device)
    pos_t = torch.as_tensor(positions, dtype=torch.float32, device=device)
    view_budgets: dict[str, int] = {}
    for cam, idx_np in _groups(cam_ids, n):
        k = max(0, min(int(budgets.get(int(cam), 0)), int(idx_np.size)))
        view_budgets[str(cam)] = int(k)
        if k <= 0:
            continue
        idx_t = torch.as_tensor(idx_np, dtype=torch.long, device=device)
        if use_redundancy:
            local_sel = redundancy_select_indices(
                token_features[idx_t],
                score_t[idx_t],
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
            local = _topk_local(scores[idx_np], k)
            mask_t[idx_t[torch.as_tensor(local, dtype=torch.long, device=device)]] = True

    mask = mask_t.detach().cpu().numpy().astype(bool)
    return mask, {
        "view_budgets": view_budgets,
        "mean_selected_similarity": mean_pairwise_cosine(token_features, mask_t),
    }


def _causal_preserving_tail_repair(
    base_mask: np.ndarray,
    desired_mask: np.ndarray,
    causal_scores: np.ndarray,
    repaired_scores: np.ndarray,
    *,
    total_k: int,
    pressure: float,
    config: GuardedSelectorConfig,
) -> tuple[np.ndarray, dict]:
    """Apply bounded replacement to the causal Top-K tail.

    ``desired_mask`` is the subset suggested by view/semantic/redundancy
    safeguards.  Instead of taking it directly, we keep the high-score causal
    seeds from ``base_mask`` unchanged and only swap a small number of low-score
    tail tokens.  The allowed swap budget grows smoothly with budget pressure.
    """
    base = np.asarray(base_mask, dtype=bool).reshape(-1)
    desired = np.asarray(desired_mask, dtype=bool).reshape(-1)
    causal = np.nan_to_num(np.asarray(causal_scores, dtype=np.float32).reshape(-1), nan=0.0)
    repaired = np.nan_to_num(np.asarray(repaired_scores, dtype=np.float32).reshape(-1), nan=0.0)
    n = int(base.size)
    k = max(0, min(int(total_k), n))
    if k <= 0 or base.sum() != k or desired.sum() != k:
        return desired.copy(), {
            "tail_repair": False,
            "tail_reason": "invalid_budget",
            "tail_replace_budget": 0,
            "tail_replaced": 0,
        }

    p = float(np.clip(pressure, 0.0, 1.0))
    seed_ratio = float(config.tail_seed_ratio_low + (config.tail_seed_ratio_high - config.tail_seed_ratio_low) * p)
    replace_ratio = float(config.tail_max_replace_low + (config.tail_max_replace_high - config.tail_max_replace_low) * p)
    seed_count = max(0, min(k, int(round(k * seed_ratio))))
    max_replace = max(0, min(k, int(round(k * replace_ratio))))
    if max_replace <= 0:
        return base.copy(), {
            "tail_repair": True,
            "tail_seed_ratio": seed_ratio,
            "tail_replace_ratio": replace_ratio,
            "tail_replace_budget": 0,
            "tail_replaced": 0,
        }

    base_idx = np.where(base)[0]
    base_order = base_idx[np.argsort(-causal[base_idx])]
    locked = np.zeros(n, dtype=bool)
    locked[base_order[:seed_count]] = True

    add_candidates = np.where(desired & ~base)[0]
    remove_candidates = np.where(base & ~desired & ~locked)[0]
    num_swap = min(max_replace, int(add_candidates.size), int(remove_candidates.size))
    if num_swap <= 0:
        return base.copy(), {
            "tail_repair": True,
            "tail_seed_ratio": seed_ratio,
            "tail_replace_ratio": replace_ratio,
            "tail_replace_budget": int(max_replace),
            "tail_replaced": 0,
            "tail_locked": int(locked.sum()),
            "tail_add_candidates": int(add_candidates.size),
            "tail_remove_candidates": int(remove_candidates.size),
        }

    add_order = add_candidates[np.argsort(-repaired[add_candidates])][:num_swap]
    remove_order = remove_candidates[np.argsort(causal[remove_candidates])][:num_swap]
    final = base.copy()
    final[remove_order] = False
    final[add_order] = True
    if int(final.sum()) != k:
        # Defensive exact-K fallback; should not be reached.
        fixed_scores = causal.copy()
        fixed_scores[final] += 10.0
        keep = _topk_local(fixed_scores, k)
        final = np.zeros(n, dtype=bool)
        final[keep] = True
    return final, {
        "tail_repair": True,
        "tail_seed_ratio": float(seed_ratio),
        "tail_replace_ratio": float(replace_ratio),
        "tail_replace_budget": int(max_replace),
        "tail_replaced": int(num_swap),
        "tail_locked": int(locked.sum()),
        "tail_add_candidates": int(add_candidates.size),
        "tail_remove_candidates": int(remove_candidates.size),
    }


def _hybrid_tail_repair(
    base_mask: np.ndarray,
    repair_mask: np.ndarray,
    causal_scores: np.ndarray,
    repair_scores: np.ndarray,
    *,
    total_k: int,
    pressure: float,
    config: GuardedSelectorConfig,
) -> tuple[np.ndarray, dict]:
    """Conservatively merge evidence-soft base tokens with learned-risk tokens.

    Unlike the generic tail repair above, this function treats ``base_mask`` as
    the already-validated strong selector result, e.g. V3mix + evidence_soft.
    It therefore locks a larger fraction of the base set and lets the learned
    repair proposal change only a tiny low-score tail.

    中文说明：
    这里不是让 RiskHead 接管剪枝结果，而是只允许它修补 base 集合中
    causal 分数最低的一小段尾部。这样可以尽量保留 prune70 上已经验证
    很强的 V3mix/evidence 结果，同时在 prune90 这类极端预算下吸收
    RiskHead 的去冗余/语义补救能力。
    """
    base = np.asarray(base_mask, dtype=bool).reshape(-1)
    repair = np.asarray(repair_mask, dtype=bool).reshape(-1)
    causal = np.nan_to_num(np.asarray(causal_scores, dtype=np.float32).reshape(-1), nan=0.0)
    repair_scores = np.nan_to_num(np.asarray(repair_scores, dtype=np.float32).reshape(-1), nan=0.0)
    n = int(base.size)
    k = max(0, min(int(total_k), n))
    if k <= 0 or base.sum() != k or repair.sum() != k:
        return base.copy(), {
            "hybrid_tail_repair": False,
            "hybrid_tail_reason": "invalid_budget",
            "hybrid_tail_replaced": 0,
            "hybrid_tail_replace_budget": 0,
        }

    p = float(np.clip(pressure, 0.0, 1.0))
    seed_ratio = float(
        config.hybrid_tail_seed_ratio_low
        + (config.hybrid_tail_seed_ratio_high - config.hybrid_tail_seed_ratio_low) * p
    )
    replace_ratio = float(
        config.hybrid_tail_max_replace_low
        + (config.hybrid_tail_max_replace_high - config.hybrid_tail_max_replace_low) * p
    )
    seed_count = max(0, min(k, int(round(k * seed_ratio))))
    max_replace = max(0, min(k, int(round(k * replace_ratio))))
    if max_replace <= 0:
        return base.copy(), {
            "hybrid_tail_repair": True,
            "hybrid_tail_seed_ratio": seed_ratio,
            "hybrid_tail_replace_ratio": replace_ratio,
            "hybrid_tail_replace_budget": 0,
            "hybrid_tail_replaced": 0,
        }

    base_idx = np.where(base)[0]
    base_order = base_idx[np.argsort(-causal[base_idx])]
    locked = np.zeros(n, dtype=bool)
    locked[base_order[:seed_count]] = True

    add_candidates = np.where(repair & ~base)[0]
    remove_candidates = np.where(base & ~repair & ~locked)[0]
    num_swap = min(max_replace, int(add_candidates.size), int(remove_candidates.size))
    if num_swap <= 0:
        return base.copy(), {
            "hybrid_tail_repair": True,
            "hybrid_tail_seed_ratio": seed_ratio,
            "hybrid_tail_replace_ratio": replace_ratio,
            "hybrid_tail_replace_budget": int(max_replace),
            "hybrid_tail_replaced": 0,
            "hybrid_tail_locked": int(locked.sum()),
            "hybrid_tail_add_candidates": int(add_candidates.size),
            "hybrid_tail_remove_candidates": int(remove_candidates.size),
        }

    add_order = add_candidates[np.argsort(-repair_scores[add_candidates])][:num_swap]
    remove_order = remove_candidates[np.argsort(causal[remove_candidates])][:num_swap]
    final = base.copy()
    final[remove_order] = False
    final[add_order] = True
    return final, {
        "hybrid_tail_repair": True,
        "hybrid_tail_seed_ratio": float(seed_ratio),
        "hybrid_tail_replace_ratio": float(replace_ratio),
        "hybrid_tail_replace_budget": int(max_replace),
        "hybrid_tail_replaced": int(num_swap),
        "hybrid_tail_locked": int(locked.sum()),
        "hybrid_tail_add_candidates": int(add_candidates.size),
        "hybrid_tail_remove_candidates": int(remove_candidates.size),
    }


def _grid_dims_for_group(n: int) -> tuple[int, int]:
    h = int(round(np.sqrt(max(1, int(n)))))
    w = int(np.ceil(int(n) / max(1, h)))
    if h * w < int(n):
        h += 1
    return h, w


def _local_neighbor_candidates(idx: np.ndarray, local_seed_pos: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Return local grid-neighbor candidates and a proximity score.

    ``idx`` is the global index array for one camera. ``local_seed_pos`` stores
    local token positions inside that camera group.
    """
    n = int(idx.size)
    if n <= 0 or local_seed_pos.size <= 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    gh, gw = _grid_dims_for_group(n)
    radius = max(1, int(radius))
    proximity = np.zeros(n, dtype=np.float32)
    for seed in np.asarray(local_seed_pos, dtype=np.int64).reshape(-1):
        if seed < 0 or seed >= n:
            continue
        sy, sx = divmod(int(seed), gw)
        for yy in range(max(0, sy - radius), min(gh, sy + radius + 1)):
            for xx in range(max(0, sx - radius), min(gw, sx + radius + 1)):
                j = yy * gw + xx
                if j >= n:
                    continue
                dist = abs(yy - sy) + abs(xx - sx)
                if dist <= 0 or dist > 2 * radius:
                    continue
                proximity[j] = max(proximity[j], 1.0 / float(1 + dist))
    cand_local = np.where(proximity > 0)[0].astype(np.int64)
    return idx[cand_local], proximity[cand_local]


def structure_context_repair_mask(
    base_mask: np.ndarray,
    causal_scores: np.ndarray,
    keep_ratio: float,
    cam_ids: np.ndarray,
    positions: np.ndarray | None = None,
    *,
    config: GuardedSelectorConfig | None = None,
) -> tuple[np.ndarray, dict]:
    """Cheap fixed-budget repair for high-prune structural evidence loss.

    The function is intentionally independent of token features and RiskHead.
    It only uses Gate scores, camera ids, and the visual token layout.
    """
    config = config or GuardedSelectorConfig()
    base = np.asarray(base_mask, dtype=bool).reshape(-1)
    scores = np.nan_to_num(np.asarray(causal_scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    n = int(base.size)
    if n == 0:
        return base.copy(), {"structure_repair": False, "structure_reason": "empty"}
    if scores.size != n:
        scores = scores[:n] if scores.size > n else np.pad(scores, (0, n - scores.size))
    cam_np = np.asarray(cam_ids).reshape(-1)[:n]
    if cam_np.size != n:
        cam_np = np.zeros(n, dtype=np.int64)
    prune_rate = 1.0 - float(keep_ratio)
    if prune_rate + 1e-8 < float(config.structure_min_prune_rate):
        return base.copy(), {
            "structure_repair": False,
            "structure_reason": "below_min_prune",
            "structure_prune_rate": float(prune_rate),
        }
    total_k = int(base.sum())
    if total_k <= 0:
        return base.copy(), {"structure_repair": False, "structure_reason": "zero_budget"}

    p = float(np.clip(prune_rate / max(1e-6, float(config.structure_min_prune_rate)), 0.0, 1.0))
    seed_ratio = float(
        config.structure_seed_ratio_low
        + (config.structure_seed_ratio_high - config.structure_seed_ratio_low) * p
    )
    replace_ratio = float(
        config.structure_max_replace_low
        + (config.structure_max_replace_high - config.structure_max_replace_low) * p
    )
    final = base.copy()
    groups = _groups(cam_np, n)
    total_replaced = 0
    per_view_info: dict[str, dict] = {}
    score_norm = _normalize01(scores)

    for cam, idx in groups:
        k_cam = int(base[idx].sum())
        if k_cam <= 1:
            continue
        seed_count = max(1, min(k_cam, int(round(k_cam * seed_ratio))))
        replace_budget = max(0, min(k_cam - seed_count, int(round(k_cam * replace_ratio))))
        if replace_budget <= 0:
            per_view_info[str(cam)] = {
                "budget": k_cam,
                "replace_budget": 0,
                "replaced": 0,
                "candidate_count": 0,
            }
            continue

        selected = idx[final[idx]]
        selected_order = selected[np.argsort(-scores[selected])]
        locked = np.zeros(n, dtype=bool)
        locked[selected_order[:seed_count]] = True

        seed_pool_count = max(1, min(k_cam, int(round(k_cam * float(config.structure_seed_top_ratio)))))
        seed_global = selected_order[:seed_pool_count]
        local_lookup = {int(g): j for j, g in enumerate(idx.tolist())}
        seed_local = np.asarray([local_lookup[int(g)] for g in seed_global if int(g) in local_lookup], dtype=np.int64)
        neigh_global, neigh_prox = _local_neighbor_candidates(
            idx,
            seed_local,
            radius=int(config.structure_neighbor_radius),
        )
        if neigh_global.size == 0:
            per_view_info[str(cam)] = {
                "budget": k_cam,
                "replace_budget": int(replace_budget),
                "replaced": 0,
                "candidate_count": 0,
            }
            continue
        cand = neigh_global[~final[neigh_global]]
        if cand.size == 0:
            per_view_info[str(cam)] = {
                "budget": k_cam,
                "replace_budget": int(replace_budget),
                "replaced": 0,
                "candidate_count": 0,
            }
            continue
        prox_map = {int(g): float(v) for g, v in zip(neigh_global.tolist(), neigh_prox.tolist())}
        prox = np.asarray([prox_map[int(g)] for g in cand.tolist()], dtype=np.float32)
        cand_score = float(config.structure_score_weight) * score_norm[cand] + float(config.structure_context_weight) * prox

        removable = idx[final[idx] & ~locked[idx]]
        if removable.size == 0:
            per_view_info[str(cam)] = {
                "budget": k_cam,
                "replace_budget": int(replace_budget),
                "replaced": 0,
                "candidate_count": int(cand.size),
            }
            continue
        num = min(int(replace_budget), int(cand.size), int(removable.size))
        add = cand[np.argsort(-cand_score)[:num]]
        remove = removable[np.argsort(scores[removable])[:num]]
        final[remove] = False
        final[add] = True
        total_replaced += int(num)
        per_view_info[str(cam)] = {
            "budget": int(k_cam),
            "seed_count": int(seed_count),
            "replace_budget": int(replace_budget),
            "replaced": int(num),
            "candidate_count": int(cand.size),
        }

    if int(final.sum()) != int(total_k):
        fixed_scores = scores.copy()
        fixed_scores[final] += 10.0
        keep = _topk_local(fixed_scores, total_k)
        final = np.zeros(n, dtype=bool)
        final[keep] = True
    return final, {
        "structure_repair": True,
        "structure_prune_rate": float(prune_rate),
        "structure_seed_ratio": float(seed_ratio),
        "structure_replace_ratio": float(replace_ratio),
        "structure_replaced": int(total_replaced),
        "structure_per_view": per_view_info,
    }


def _phase_name(phase_info: dict | None) -> str:
    if not phase_info:
        return "unknown"
    phase = str(phase_info.get("phase", "unknown")).lower().replace("-", "_")
    if phase in {"search", "approach"}:
        return "approach"
    if phase in {"grasp", "contact", "grasp_contact"}:
        return "grasp"
    if phase in {"place", "close", "place_close"}:
        return "place"
    if phase in {"transport", "move"}:
        return "transport"
    return "unknown"


def _auto_wrist_cam(cam_ids: np.ndarray, config: GuardedSelectorConfig) -> int | None:
    cams = sorted(set(np.asarray(cam_ids).reshape(-1).astype(int).tolist()))
    if not cams:
        return None
    if int(config.phase_wrist_cam_id) >= 0 and int(config.phase_wrist_cam_id) in cams:
        return int(config.phase_wrist_cam_id)
    # LIBERO/OpenVLA-OFT uses agentview first and wrist second in the current
    # two-view setup.  For more views this still picks the last camera as the
    # local/manipulator view by convention, while remaining harmless if the
    # caller disables phase-aware view budgets.
    return int(max(cams))


def _phase_wrist_min_share(
    phase: str,
    confidence: float | None,
    config: GuardedSelectorConfig,
    *,
    phase_info: dict | None = None,
) -> float:
    if phase == "grasp":
        base = float(config.phase_wrist_min_grasp)
    elif phase == "place":
        base = float(config.phase_wrist_min_place)
    elif phase == "transport":
        base = float(config.phase_wrist_min_transport)
    else:
        base = float(config.phase_wrist_min_approach)
    if confidence is not None and confidence < float(config.phase_conf_low_threshold):
        # Low confidence means the current high-score region may be wrong.  Do not
        # over-commit the budget to wrist even in contact-like phases.
        base = min(base, 0.50)
    wrist_max = float(config.phase_wrist_max)
    profile = str((phase_info or {}).get("semantic_profile", "neutral"))
    if profile in {"multi_object_conservative", "paired_placement_conservative"}:
        # Basket / multi-object tasks often need stable object-destination
        # coverage.  Avoid spending too much of the tiny P90 budget on wrist.
        if phase == "grasp":
            base = min(base, 0.50)
        elif phase == "transport":
            base = min(base, 0.45)
        elif phase == "place":
            base = min(base, 0.44)
        wrist_max = min(wrist_max, 0.60)
    return float(np.clip(base, 0.0, wrist_max))


def _phase_view_budgets(
    scores: np.ndarray,
    cam_ids: np.ndarray,
    total_k: int,
    *,
    phase_info: dict | None,
    config: GuardedSelectorConfig,
    confidence: float | None = None,
    per_view_normalized: bool = False,
) -> tuple[dict[int, int], dict]:
    """Causal-mass view budgets with a cheap phase-aware wrist floor."""
    score_norm = _normalize01_per_group(scores, cam_ids) if per_view_normalized else _normalize01(scores)
    budgets = _bounded_view_budgets(
        score_norm,
        cam_ids,
        int(total_k),
        min_share=float(config.view_min_budget_share),
        max_share=float(config.view_max_budget_share),
    )
    groups = _groups(cam_ids, int(score_norm.size))
    if len(groups) <= 1:
        return budgets, {"phase_view_budget": False, "phase_view_reason": "single_view"}
    phase = _phase_name(phase_info)
    wrist_cam = _auto_wrist_cam(cam_ids, config)
    if wrist_cam is None or wrist_cam not in budgets:
        return budgets, {"phase_view_budget": False, "phase_view_reason": "no_wrist_cam"}

    wrist_min_share = _phase_wrist_min_share(phase, confidence, config, phase_info=phase_info)
    wrist_cap_share = float(np.clip(config.phase_wrist_max, wrist_min_share, 1.0))
    wrist_floor = int(np.floor(int(total_k) * wrist_min_share))
    wrist_cap = int(np.ceil(int(total_k) * wrist_cap_share))
    wrist_size = int(next((idx.size for cam, idx in groups if int(cam) == int(wrist_cam)), total_k))
    wrist_floor = max(0, min(wrist_floor, wrist_size, int(total_k)))
    wrist_cap = max(wrist_floor, min(wrist_cap, wrist_size, int(total_k)))

    before = dict(budgets)
    if budgets[wrist_cam] < wrist_floor:
        need = int(wrist_floor - budgets[wrist_cam])
        donors = [cam for cam, _ in groups if int(cam) != int(wrist_cam)]
        donors = sorted(donors, key=lambda c: budgets.get(int(c), 0), reverse=True)
        for donor in donors:
            can = max(0, int(budgets[donor] - np.floor(int(total_k) * float(config.view_min_budget_share))))
            take = min(need, can)
            if take > 0:
                budgets[donor] -= take
                budgets[wrist_cam] += take
                need -= take
            if need <= 0:
                break
    elif budgets[wrist_cam] > wrist_cap:
        extra = int(budgets[wrist_cam] - wrist_cap)
        budgets[wrist_cam] -= extra
        receivers = [cam for cam, _ in groups if int(cam) != int(wrist_cam)]
        receivers = sorted(receivers, key=lambda c: budgets.get(int(c), 0))
        for recv in receivers:
            budgets[recv] += extra
            break

    # Exact-sum repair under all edge cases.
    diff = int(total_k - sum(budgets.values()))
    if diff != 0:
        order = sorted(groups, key=lambda x: float(score_norm[x[1]].max()) if x[1].size else -np.inf, reverse=diff > 0)
        while diff != 0:
            progressed = False
            for cam, idx in order:
                cam = int(cam)
                if diff > 0 and budgets[cam] < int(idx.size):
                    budgets[cam] += 1
                    diff -= 1
                    progressed = True
                elif diff < 0 and budgets[cam] > 0:
                    budgets[cam] -= 1
                    diff += 1
                    progressed = True
                if diff == 0:
                    break
            if not progressed:
                break
    return budgets, {
        "phase_view_budget": True,
        "phase": phase,
        "phase_wrist_cam": int(wrist_cam),
        "phase_wrist_min_share": float(wrist_min_share),
        "phase_view_budgets_before": {str(k): int(v) for k, v in before.items()},
        "phase_view_budgets_after": {str(k): int(v) for k, v in budgets.items()},
    }


def _score_confidence_metrics(
    scores: np.ndarray,
    mask: np.ndarray,
    cam_ids: np.ndarray,
    positions: np.ndarray,
    *,
    config: GuardedSelectorConfig,
) -> dict:
    scores = _normalize01(scores)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    n = int(scores.size)
    k = int(mask.sum())
    if n <= 1 or k <= 0:
        return {"confidence": 0.0, "confidence_level": "low", "score_margin": 0.0, "entropy_conf": 0.0}
    selected = scores[mask]
    unselected = scores[~mask]
    q90 = float(np.quantile(scores, 0.90))
    q50 = float(np.quantile(scores, 0.50))
    spread_conf = float(np.clip((q90 - q50) / 0.30, 0.0, 1.0))
    if unselected.size:
        boundary_margin = float(selected.min() - np.partition(unselected, -1)[-1])
    else:
        boundary_margin = float(selected.min())
    margin_conf = float(np.clip((boundary_margin + 0.05) / 0.16, 0.0, 1.0))
    temp = 8.0
    logits = scores * temp
    logits = logits - float(logits.max())
    probs = np.exp(logits)
    probs = probs / max(float(probs.sum()), 1e-8)
    entropy = float(-(probs * np.log(probs + 1e-12)).sum() / np.log(max(2, n)))
    entropy_conf = float(np.clip(1.0 - entropy, 0.0, 1.0))
    concentration = _spatial_concentration(mask, cam_ids, positions, int(config.spatial_bin_grid))
    # Confidence should capture score reliability, not whether a high-confidence
    # set still needs context repair.  Concentration is reported separately and
    # handled by phase-specific repair.
    confidence = float(0.50 * spread_conf + 0.30 * margin_conf + 0.20 * entropy_conf)
    if confidence >= float(config.phase_conf_high_threshold):
        level = "high"
    elif confidence < float(config.phase_conf_low_threshold):
        level = "low"
    else:
        level = "medium"
    return {
        "confidence": confidence,
        "confidence_level": level,
        "score_spread_conf": float(spread_conf),
        "score_margin_conf": float(margin_conf),
        "entropy_conf": float(entropy_conf),
        "score_margin": float(boundary_margin),
        "spatial_concentration": float(concentration),
    }


def _spatial_diversity_repair_mask(
    base_mask: np.ndarray,
    causal_scores: np.ndarray,
    cam_ids: np.ndarray,
    positions: np.ndarray,
    *,
    replace_ratio: float,
    confidence: float,
    config: GuardedSelectorConfig,
) -> tuple[np.ndarray, dict]:
    """Replace a small tail by high-score candidates from under-covered bins."""
    base = np.asarray(base_mask, dtype=bool).reshape(-1)
    scores = _normalize01(causal_scores)
    cam_np = np.asarray(cam_ids).reshape(-1)[: base.size]
    pos_np = np.asarray(positions, dtype=np.float32).reshape(base.size, -1)
    final = base.copy()
    total_replaced = 0
    per_view = {}
    grid = max(2, int(config.phase_diversity_grid))

    for cam, idx in _groups(cam_np, int(base.size)):
        k_cam = int(final[idx].sum())
        if k_cam <= 2:
            continue
        selected = idx[final[idx]]
        selected_order = selected[np.argsort(-scores[selected])]
        lock_count = max(1, min(k_cam, int(round(k_cam * 0.72))))
        locked = np.zeros(base.size, dtype=bool)
        locked[selected_order[:lock_count]] = True
        replace_budget = max(0, min(k_cam - lock_count, int(round(k_cam * float(replace_ratio)))))
        if replace_budget <= 0:
            per_view[str(cam)] = {"replaced": 0, "replace_budget": 0}
            continue

        xy = np.clip(pos_np[idx, :2], 0.0, 0.999999)
        bins = np.floor(xy * grid).astype(np.int64)
        flat = bins[:, 0] * grid + bins[:, 1]
        local_lookup = {int(g): j for j, g in enumerate(idx.tolist())}
        selected_local = np.asarray([local_lookup[int(g)] for g in selected if int(g) in local_lookup], dtype=np.int64)
        selected_bins = flat[selected_local] if selected_local.size else np.zeros(0, dtype=np.int64)
        counts = np.bincount(selected_bins, minlength=grid * grid).astype(np.int64)

        pool_n = max(k_cam + replace_budget, int(round(k_cam * float(config.phase_candidate_pool_ratio))))
        pool_local = _topk_local(scores[idx], min(int(idx.size), pool_n))
        pool_global = idx[pool_local]
        cand = pool_global[~final[pool_global]]
        if cand.size == 0:
            per_view[str(cam)] = {"replaced": 0, "replace_budget": int(replace_budget), "candidate_count": 0}
            continue
        cand_local = np.asarray([local_lookup[int(g)] for g in cand if int(g) in local_lookup], dtype=np.int64)
        cand = np.asarray([int(idx[j]) for j in cand_local], dtype=np.int64)
        cand_bins = flat[cand_local]
        # Prefer high-score candidates in bins with low current coverage.
        novelty = 1.0 / (1.0 + counts[cand_bins].astype(np.float32))
        cand_score = scores[cand] + 0.25 * novelty
        add_order = cand[np.argsort(-cand_score)]

        removable = idx[final[idx] & ~locked[idx]]
        if removable.size == 0:
            per_view[str(cam)] = {
                "replaced": 0,
                "replace_budget": int(replace_budget),
                "candidate_count": int(cand.size),
            }
            continue
        removable_local = np.asarray([local_lookup[int(g)] for g in removable], dtype=np.int64)
        removable_bins = flat[removable_local]
        # Remove low-score tokens from over-covered bins first.
        remove_pressure = counts[removable_bins].astype(np.float32)
        remove_score = scores[removable] - 0.10 * remove_pressure
        remove_order = removable[np.argsort(remove_score)]

        num = min(int(replace_budget), int(add_order.size), int(remove_order.size))
        final[remove_order[:num]] = False
        final[add_order[:num]] = True
        total_replaced += int(num)
        per_view[str(cam)] = {
            "replaced": int(num),
            "replace_budget": int(replace_budget),
            "candidate_count": int(cand.size),
            "selected_bins_before": int(np.count_nonzero(counts)),
        }
    return final, {
        "phase_diversity_repair": True,
        "phase_diversity_replaced": int(total_replaced),
        "phase_diversity_replace_ratio": float(replace_ratio),
        "phase_diversity_confidence": float(confidence),
        "phase_diversity_per_view": per_view,
    }


def phase_confidence_repair_mask(
    base_mask: np.ndarray,
    causal_scores: np.ndarray,
    keep_ratio: float,
    cam_ids: np.ndarray,
    positions: np.ndarray,
    *,
    phase_info: dict | None,
    config: GuardedSelectorConfig | None = None,
) -> tuple[np.ndarray, dict]:
    """Phase-aware, confidence-gated low-latency protection rule."""
    config = config or GuardedSelectorConfig()
    prune_rate = 1.0 - float(keep_ratio)
    if prune_rate + 1e-8 < float(config.phase_min_prune_rate):
        return np.asarray(base_mask, dtype=bool).copy(), {
            "phase_confidence_repair": False,
            "phase_confidence_reason": "below_min_prune",
            "phase_prune_rate": float(prune_rate),
        }
    base = np.asarray(base_mask, dtype=bool).reshape(-1)
    scores = np.asarray(causal_scores, dtype=np.float32).reshape(-1)[: base.size]
    cam_np = np.asarray(cam_ids).reshape(-1)[: base.size]
    pos_np = np.asarray(positions, dtype=np.float32).reshape(base.size, -1)
    phase = _phase_name(phase_info)
    conf = _score_confidence_metrics(scores, base, cam_np, pos_np, config=config)
    level = str(conf["confidence_level"])
    confidence = float(conf["confidence"])

    if level == "low":
        mode = "diversity"
    elif phase in {"grasp", "place"}:
        mode = "structure"
    elif phase == "approach":
        mode = "diversity"
    else:
        mode = "mixed"

    # Keep the repair tiny when the selector is uncertain.  When it is confident
    # and the phase is contact/place, spend most of the tail budget on local
    # structure; otherwise spend it on high-score spatial redundancy reduction.
    if mode == "structure":
        struct_scale = 1.0
        div_ratio = float(config.phase_diversity_replace_low)
    elif mode == "mixed":
        struct_scale = 0.65
        div_ratio = 0.5 * (
            float(config.phase_diversity_replace_low) + float(config.phase_diversity_replace_high)
        )
    else:
        struct_scale = 0.25
        div_ratio = float(config.phase_diversity_replace_high)
    profile = str((phase_info or {}).get("semantic_profile", "neutral"))
    if profile in {"multi_object_conservative", "paired_placement_conservative"}:
        # Multi-object / basket tasks are easily hurt by aggressive context
        # repair because one object's neighborhood can steal budget from the
        # second object or destination. Keep this path deliberately light.
        struct_scale *= 0.56
        div_ratio = min(float(div_ratio), 0.08)
        if mode == "structure":
            div_ratio = min(float(div_ratio), 0.01)
        elif mode == "mixed":
            div_ratio = min(float(div_ratio), 0.045)

    final = base.copy()
    structure_info = {"structure_repair": False, "structure_replaced": 0}
    if struct_scale > 0:
        struct_cfg = replace(
            config,
            enable_structure_repair=True,
            structure_min_prune_rate=float(config.phase_min_prune_rate),
            structure_max_replace_low=float(config.structure_max_replace_low) * struct_scale,
            structure_max_replace_high=float(config.structure_max_replace_high) * struct_scale,
        )
        final, structure_info = structure_context_repair_mask(
            final,
            scores,
            keep_ratio,
            cam_np,
            pos_np,
            config=struct_cfg,
        )
    diversity_info = {"phase_diversity_repair": False, "phase_diversity_replaced": 0}
    if div_ratio > 0:
        final, diversity_info = _spatial_diversity_repair_mask(
            final,
            scores,
            cam_np,
            pos_np,
            replace_ratio=div_ratio,
            confidence=confidence,
            config=config,
        )
    if int(final.sum()) != int(base.sum()):
        fixed_scores = scores.copy()
        fixed_scores[final] += 10.0
        keep = _topk_local(fixed_scores, int(base.sum()))
        final = np.zeros_like(base, dtype=bool)
        final[keep] = True
    info = {
        "phase_confidence_repair": True,
        "phase_confidence_mode": mode,
        "phase": phase,
        "semantic_profile": profile,
        "phase_raw_info": dict(phase_info or {}),
        "phase_prune_rate": float(prune_rate),
        **conf,
    }
    info.update(structure_info)
    info.update(diversity_info)
    return final, info


def _select_guarded_candidate(
    token_features: torch.Tensor,
    scores: np.ndarray,
    cam_np: np.ndarray,
    pos_np: np.ndarray,
    total_k: int,
    base_mask: np.ndarray,
    semantic_scores: np.ndarray | None,
    risk_alphas: dict,
    *,
    config: GuardedSelectorConfig,
    module_threshold: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build one guarded candidate subset from precomputed risk alphas."""
    use_view_budget = bool(
        config.enable_view_budget
        and float(risk_alphas.get("alpha_view", 0.0)) >= module_threshold
    )
    if use_view_budget:
        budgets = _bounded_view_budgets(
            scores,
            cam_np,
            total_k,
            min_share=float(config.view_min_budget_share),
            max_share=float(config.view_max_budget_share),
        )
    else:
        budgets = {}
        for cam, idx in _groups(cam_np, int(scores.size)):
            budgets[int(cam)] = int(base_mask[idx].sum())

    repaired_scores, sem_iou, trigger_semantic, anchor_counts = _semantic_iou_and_boost(
        scores,
        semantic_scores,
        cam_np,
        budgets,
        semantic_anchor_ratio=float(config.semantic_anchor_ratio)
        if config.enable_semantic_rescue
        and float(risk_alphas.get("alpha_semantic", 0.0)) >= module_threshold
        else 0.0,
        semantic_iou_threshold=float(config.semantic_iou_threshold),
        semantic_bonus=float(config.semantic_bonus) * max(0.0, float(risk_alphas.get("alpha_semantic", 1.0))),
    )

    prelim_mask, _ = _select_with_budgets(
        token_features,
        repaired_scores,
        cam_np,
        pos_np,
        budgets,
        use_redundancy=False,
        config=config,
    )
    guarded_conc = _spatial_concentration(prelim_mask, cam_np, pos_np, int(config.spatial_bin_grid))
    prelim_similarity = mean_pairwise_cosine(
        token_features,
        torch.as_tensor(prelim_mask, dtype=torch.bool, device=token_features.device),
    )
    trigger_redundancy = bool(
        config.enable_redundancy
        and float(risk_alphas.get("alpha_redundancy", 0.0)) >= module_threshold
        and (
            guarded_conc > float(config.spatial_concentration_threshold)
            or prelim_similarity > float(config.feature_similarity_threshold)
        )
    )
    final_mask, info = _select_with_budgets(
        token_features,
        repaired_scores,
        cam_np,
        pos_np,
        budgets,
        use_redundancy=trigger_redundancy,
        config=config,
    )
    info.update(
        {
            "use_view_budget": bool(use_view_budget),
            "guarded_spatial_concentration": float(info.get("guarded_spatial_concentration", 0.0)),
            "guarded_mean_selected_similarity": float(prelim_similarity),
            "trigger_redundancy": bool(trigger_redundancy),
            "trigger_semantic": bool(trigger_semantic),
            "semantic_iou": float(sem_iou),
            "anchor_counts": anchor_counts,
            "redundancy_mode": str(config.redundancy_mode) if trigger_redundancy else "none",
            "lambda_redundancy": float(config.lambda_redundancy) if trigger_redundancy else 0.0,
        }
    )
    return final_mask, repaired_scores, info


def guarded_select_mask(
    token_features: torch.Tensor,
    causal_scores,
    keep_ratio: float,
    cam_ids,
    *,
    positions: torch.Tensor | np.ndarray,
    semantic_scores: np.ndarray | None = None,
    state: ComplementarySelectorState | None = None,
    reset: bool = False,
    config: GuardedSelectorConfig | None = None,
    risk_head: RiskHead | None = None,
    phase_info: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Return fixed-budget V1.5 guarded mask."""
    config = config or GuardedSelectorConfig()
    if token_features.dim() == 3:
        token_features = token_features[0]
    n = int(token_features.shape[0])
    scores_np = np.asarray(
        causal_scores.detach().cpu().numpy() if isinstance(causal_scores, torch.Tensor) else causal_scores,
        dtype=np.float32,
    ).reshape(-1)[:n]
    cam_np = np.asarray(cam_ids.detach().cpu().numpy() if isinstance(cam_ids, torch.Tensor) else cam_ids).reshape(-1)[:n]
    pos_np = np.asarray(
        positions.detach().cpu().numpy() if isinstance(positions, torch.Tensor) else positions,
        dtype=np.float32,
    ).reshape(n, -1)

    total_k = target_keep_count(n, float(keep_ratio), cam_np)
    prune_rate = 1.0 - float(keep_ratio)
    phase_view_info = {}
    base_policy = str(config.base_budget_policy).lower()
    if base_policy in {"view_adaptive", "per_view_adaptive"}:
        if bool(config.enable_phase_confidence_repair):
            phase_budgets, phase_view_info = _phase_view_budgets(
                scores_np,
                cam_np,
                total_k,
                phase_info=phase_info,
                config=config,
                confidence=None,
                per_view_normalized=base_policy == "per_view_adaptive",
            )
            base_mask, _ = _select_with_budgets(
                token_features,
                scores_np,
                cam_np,
                pos_np,
                phase_budgets,
                use_redundancy=False,
                config=config,
            )
        else:
            if base_policy == "per_view_adaptive":
                base_mask = per_view_adaptive_mask(
                    scores_np,
                    keep_ratio,
                    cam_np,
                    min_budget_share=float(config.view_min_budget_share),
                    max_budget_share=float(config.view_max_budget_share),
                )
            else:
                base_mask = view_adaptive_mask(
                    scores_np,
                    keep_ratio,
                    cam_np,
                    min_budget_share=float(config.view_min_budget_share),
                    max_budget_share=float(config.view_max_budget_share),
                )
    else:
        base_mask = topk_mask(scores_np, keep_ratio, cam_np, per_camera=True)
    base_conc = _spatial_concentration(base_mask, cam_np, pos_np, int(config.spatial_bin_grid))
    base_mask_t = torch.as_tensor(base_mask, dtype=torch.bool, device=token_features.device)
    base_similarity = mean_pairwise_cosine(token_features, base_mask_t)
    prev_for_iou = None
    base_temporal_iou = -1.0
    if state is not None and state.prev_mask is not None and state.prev_mask.shape == base_mask_t.shape:
        prev_for_iou = state.prev_mask.to(device=token_features.device, dtype=torch.bool)
        union = torch.logical_or(prev_for_iou, base_mask_t).sum().item()
        if union > 0:
            base_temporal_iou = float(torch.logical_and(prev_for_iou, base_mask_t).sum().item() / union)

    risk_cfg = EvidenceRiskConfig(
        spatial_concentration_threshold=float(config.spatial_concentration_threshold),
        view_low=float(config.view_min_budget_share),
        view_high=float(config.view_max_budget_share),
        semantic_iou_threshold=float(config.semantic_iou_threshold),
        score_margin_threshold=float(config.risk_score_margin_threshold),
        feature_similarity_threshold=float(config.feature_similarity_threshold),
        weight_concentration=float(config.risk_weight_concentration),
        weight_view=float(config.risk_weight_view),
        weight_semantic=float(config.risk_weight_semantic),
        weight_uncertainty=float(config.risk_weight_uncertainty),
        weight_similarity=float(config.risk_weight_similarity),
        bias=float(config.risk_bias),
        temperature=float(config.risk_temperature),
        active_threshold=float(config.risk_active_threshold),
    )
    risk_features = risk_feature_dict(
        scores_np,
        base_mask,
        cam_np,
        pos_np,
        semantic_scores=semantic_scores,
        token_features=token_features,
        config=risk_cfg,
    )
    risk_mode = str(config.risk_mode).lower()
    if risk_mode == "prune_rate":
        guard_active = prune_rate + 1e-8 >= float(config.min_prune_rate_for_guard)
        semantic_allowed = prune_rate + 1e-8 >= float(config.min_prune_rate_for_semantic)
        risk_alphas = {
            "active": bool(guard_active),
            "alpha_redundancy": 1.0 if guard_active else 0.0,
            "alpha_view": 1.0 if guard_active else 0.0,
            "alpha_semantic": 1.0 if semantic_allowed else 0.0,
            "alpha_aggregate": 1.0 if guard_active else 0.0,
        }
    elif risk_mode == "evidence":
        risk_alphas = evidence_alphas(risk_features, active_threshold=float(config.risk_active_threshold))
        guard_active = bool(risk_alphas["active"])
        semantic_allowed = float(risk_alphas["alpha_semantic"]) > 0.0
    elif risk_mode in {"evidence_soft", "evidence_continuous"}:
        risk_alphas = evidence_soft_alphas(risk_features, active_threshold=0.0)
        guard_active = bool(risk_alphas["active"])
        semantic_allowed = float(risk_alphas["alpha_semantic"]) > 0.0
    elif risk_mode == "learned":
        if risk_head is None:
            risk_alphas = evidence_alphas(risk_features, active_threshold=float(config.risk_active_threshold))
            risk_mode = "learned_fallback_evidence"
        else:
            risk_alphas = learned_alphas(
                risk_head,
                risk_features,
                device=token_features.device,
                active_threshold=float(config.risk_active_threshold),
            )
        guard_active = bool(risk_alphas["active"])
        semantic_allowed = float(risk_alphas["alpha_semantic"]) > 0.0
    else:
        raise ValueError(f"Unknown guarded risk_mode: {config.risk_mode}")

    # Conservative continuous pressure damping.  This is designed for the
    # "V1-new at low pruning, guarded repair at high pruning" setting: it keeps
    # the same code path for all prune rates, but makes safeguard alphas too
    # small to affect low-risk / low-compression frames.
    if bool(config.risk_scale_by_prune) and risk_mode != "prune_rate":
        ref = max(1e-6, float(config.risk_prune_reference))
        pressure = float(np.clip(prune_rate / ref, 0.0, 1.0) ** max(0.0, float(config.risk_prune_power)))
        for key in ("alpha_redundancy", "alpha_view", "alpha_semantic"):
            risk_alphas[key] = float(risk_alphas.get(key, 0.0)) * pressure
        risk_alphas["alpha_budget_pressure"] = pressure
        risk_alphas["active"] = bool(
            risk_alphas.get("active", False)
            and max(
                float(risk_alphas.get("alpha_redundancy", 0.0)),
                float(risk_alphas.get("alpha_view", 0.0)),
                float(risk_alphas.get("alpha_semantic", 0.0)),
            )
            >= float(config.risk_module_active_threshold)
        )
        guard_active = bool(risk_alphas["active"])
        semantic_allowed = float(risk_alphas.get("alpha_semantic", 0.0)) >= float(config.risk_module_active_threshold)
    else:
        pressure = float(np.clip(prune_rate / max(1e-6, float(config.risk_prune_reference)), 0.0, 1.0))

    if not guard_active:
        if bool(config.enable_phase_confidence_repair):
            repaired_mask, phase_repair_info = phase_confidence_repair_mask(
                base_mask,
                scores_np,
                keep_ratio,
                cam_np,
                pos_np,
                phase_info=phase_info,
                config=config,
            )
            if bool(phase_repair_info.get("phase_confidence_repair", False)):
                final_mask_t = torch.as_tensor(repaired_mask, dtype=torch.bool, device=token_features.device)
                if state is not None and config.enable_temporal_memory:
                    state.prev_mask = final_mask_t.detach().clone()
                    state.memory_scores = torch.zeros_like(final_mask_t, dtype=torch.float32)
                return repaired_mask, {
                    "guarded": True,
                    "active": True,
                    "reason": "phase_confidence_repair_threshold",
                    "risk_mode": risk_mode,
                    "risk_features": risk_features,
                    "risk_alphas": risk_alphas,
                    "kept_tokens": int(repaired_mask.sum()),
                    "budget": int(repaired_mask.sum()),
                    "base_spatial_concentration": float(base_conc),
                    "base_mean_selected_similarity": float(base_similarity),
                    "base_temporal_iou": float(base_temporal_iou),
                    **phase_view_info,
                    **phase_repair_info,
                }
        if bool(config.enable_structure_repair):
            repaired_mask, structure_info = structure_context_repair_mask(
                base_mask,
                scores_np,
                keep_ratio,
                cam_np,
                pos_np,
                config=config,
            )
            if bool(structure_info.get("structure_repair", False)):
                final_mask_t = torch.as_tensor(repaired_mask, dtype=torch.bool, device=token_features.device)
                if state is not None and config.enable_temporal_memory:
                    state.prev_mask = final_mask_t.detach().clone()
                    state.memory_scores = torch.zeros_like(final_mask_t, dtype=torch.float32)
                return repaired_mask, {
                    "guarded": True,
                    "active": True,
                    "reason": "structure_repair_threshold",
                    "risk_mode": risk_mode,
                    "risk_features": risk_features,
                    "risk_alphas": risk_alphas,
                    "kept_tokens": int(repaired_mask.sum()),
                    "budget": int(repaired_mask.sum()),
                    "base_spatial_concentration": float(base_conc),
                    "base_mean_selected_similarity": float(base_similarity),
                    "base_temporal_iou": float(base_temporal_iou),
                    **phase_view_info,
                    **structure_info,
                }
        if state is not None and config.enable_temporal_memory:
            state.prev_mask = base_mask_t.detach().clone()
            state.memory_scores = torch.zeros_like(base_mask_t, dtype=torch.float32)
        return base_mask, {
            "guarded": True,
            "active": False,
            "reason": "low_evidence_risk" if risk_mode != "prune_rate" else "below_min_prune",
            "risk_mode": risk_mode,
            "risk_features": risk_features,
            "risk_alphas": risk_alphas,
            "kept_tokens": int(base_mask.sum()),
            "budget": int(base_mask.sum()),
            "base_spatial_concentration": float(base_conc),
            "base_mean_selected_similarity": float(base_similarity),
            "base_temporal_iou": float(base_temporal_iou),
            **phase_view_info,
        }

    scores = _normalize01(scores_np) if config.normalize_scores else np.nan_to_num(scores_np, nan=0.0)
    trigger_memory = bool(
        config.enable_temporal_memory
        and state is not None
        and not reset
        and prev_for_iou is not None
        and (
            base_temporal_iou < 0.0
            or base_temporal_iou < float(config.temporal_iou_threshold)
        )
    )
    memory = torch.zeros(n, dtype=torch.float32, device=token_features.device)
    if config.enable_temporal_memory:
        score_t_for_memory = torch.as_tensor(scores, dtype=torch.float32, device=token_features.device)
        cam_t_for_memory = torch.as_tensor(cam_np, dtype=torch.long, device=token_features.device)
        pos_t_for_memory = torch.as_tensor(pos_np, dtype=torch.float32, device=token_features.device)
        memory = temporal_memory_bonus(
            score_t_for_memory,
            cam_t_for_memory,
            pos_t_for_memory,
            state,
            reset=reset,
            memory_decay=float(config.memory_decay),
            neighbor_radius=float(config.memory_neighbor_radius),
        )
        if trigger_memory:
            scores = scores + float(config.lambda_memory) * memory.detach().cpu().numpy()

    module_threshold = float(config.risk_module_active_threshold) if risk_mode != "prune_rate" else 0.0
    final_mask, repaired_scores, info = _select_guarded_candidate(
        token_features,
        scores,
        cam_np,
        pos_np,
        total_k,
        base_mask,
        semantic_scores if semantic_allowed else None,
        risk_alphas,
        config=config,
        module_threshold=module_threshold,
    )

    tail_info = {}
    if bool(config.enable_tail_repair):
        final_mask, tail_info = _causal_preserving_tail_repair(
            base_mask,
            final_mask,
            scores_np,
            repaired_scores,
            total_k=total_k,
            pressure=float(pressure),
            config=config,
        )

    hybrid_info = {}
    if bool(config.enable_hybrid_tail_repair) and risk_head is not None:
        learned_raw = learned_alphas(
            risk_head,
            risk_features,
            device=token_features.device,
            active_threshold=0.0,
        )
        learned_alphas_scaled = dict(learned_raw)
        if bool(config.risk_scale_by_prune):
            for key in ("alpha_redundancy", "alpha_view", "alpha_semantic"):
                learned_alphas_scaled[key] = float(learned_alphas_scaled.get(key, 0.0)) * float(pressure)
        repair_mask, repair_scores, repair_info = _select_guarded_candidate(
            token_features,
            scores,
            cam_np,
            pos_np,
            total_k,
            base_mask,
            semantic_scores,
            learned_alphas_scaled,
            config=config,
            module_threshold=float(config.risk_module_active_threshold),
        )
        hybrid_mask, hybrid_info = _hybrid_tail_repair(
            final_mask,
            repair_mask,
            scores_np,
            repair_scores,
            total_k=total_k,
            pressure=float(pressure),
            config=config,
        )
        final_mask = hybrid_mask
        hybrid_info.update(
            {
                "hybrid_repair_risk_alphas": learned_alphas_scaled,
                "hybrid_repair_trigger_redundancy": bool(repair_info.get("trigger_redundancy", False)),
                "hybrid_repair_trigger_semantic": bool(repair_info.get("trigger_semantic", False)),
                "hybrid_repair_use_view_budget": bool(repair_info.get("use_view_budget", False)),
                "hybrid_repair_semantic_iou": float(repair_info.get("semantic_iou", 1.0)),
            }
        )

    structure_info = {}
    if bool(config.enable_structure_repair):
        final_mask, structure_info = structure_context_repair_mask(
            final_mask,
            scores_np,
            keep_ratio,
            cam_np,
            pos_np,
            config=config,
        )

    phase_repair_info = {}
    if bool(config.enable_phase_confidence_repair):
        final_mask, phase_repair_info = phase_confidence_repair_mask(
            final_mask,
            scores_np,
            keep_ratio,
            cam_np,
            pos_np,
            phase_info=phase_info,
            config=config,
        )

    # Last exact-budget safety check.  In normal path this should already hold.
    if int(final_mask.sum()) != int(total_k):
        fill_scores = scores.copy()
        fill_scores[final_mask] += 10.0
        local = _topk_local(fill_scores, total_k)
        fixed = np.zeros(n, dtype=bool)
        fixed[local] = True
        final_mask = fixed
    final_mask_t = torch.as_tensor(final_mask, dtype=torch.bool, device=token_features.device)
    final_temporal_iou = -1.0
    if state is not None and config.enable_temporal_memory:
        if prev_for_iou is not None and prev_for_iou.shape == final_mask_t.shape:
            union = torch.logical_or(prev_for_iou, final_mask_t).sum().item()
            if union > 0:
                final_temporal_iou = float(torch.logical_and(prev_for_iou, final_mask_t).sum().item() / union)
        state.prev_mask = final_mask_t.detach().clone()
        state.memory_scores = memory.detach().clone()

    info.update(
        {
            "guarded": True,
            "active": True,
            "risk_mode": risk_mode,
            "risk_features": risk_features,
            "risk_alphas": risk_alphas,
            "budget": int(total_k),
            "kept_tokens": int(final_mask.sum()),
            "base_spatial_concentration": float(base_conc),
            "guarded_spatial_concentration": float(info.get("guarded_spatial_concentration", 0.0)),
            "base_mean_selected_similarity": float(base_similarity),
            "guarded_mean_selected_similarity": float(info.get("guarded_mean_selected_similarity", 0.0)),
            "trigger_redundancy": bool(info.get("trigger_redundancy", False)),
            "trigger_semantic": bool(info.get("trigger_semantic", False)),
            "trigger_memory": bool(trigger_memory),
            "tail_repair": bool(config.enable_tail_repair),
            "hybrid_tail_repair": bool(config.enable_hybrid_tail_repair),
            "structure_repair": bool(structure_info.get("structure_repair", False)),
            "structure_replaced": int(structure_info.get("structure_replaced", 0)),
            "phase_confidence_repair": bool(phase_repair_info.get("phase_confidence_repair", False)),
            "phase_confidence_mode": str(phase_repair_info.get("phase_confidence_mode", "none")),
            "semantic_iou": float(info.get("semantic_iou", 1.0)),
            "base_temporal_iou": float(base_temporal_iou),
            "temporal_iou": float(final_temporal_iou),
            "mean_memory_bonus": float(memory[final_mask_t].mean().item()) if final_mask_t.any() else 0.0,
            "anchor_counts": info.get("anchor_counts", {"semantic": 0}),
            "use_view_budget": bool(info.get("use_view_budget", False)),
            "view_min_budget_share": float(config.view_min_budget_share),
            "view_max_budget_share": float(config.view_max_budget_share),
            "redundancy_mode": str(info.get("redundancy_mode", "none")),
            "lambda_redundancy": float(info.get("lambda_redundancy", 0.0)),
            "feature_similarity_threshold": float(config.feature_similarity_threshold),
            "temporal_iou_threshold": float(config.temporal_iou_threshold),
            **phase_view_info,
        }
    )
    info.update(tail_info)
    info.update(hybrid_info)
    info.update(structure_info)
    info.update(phase_repair_info)
    return final_mask, info
