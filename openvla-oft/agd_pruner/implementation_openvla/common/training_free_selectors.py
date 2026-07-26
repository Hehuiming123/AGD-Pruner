"""Training-free VLA pruning baselines adapted to OpenVLA-OFT.

The goal of this module is to reproduce method-level ideas from open / paper
baselines inside our unified OpenVLA-OFT pruning server:

* VLA-Pruner: dual-objective semantic + temporally smoothed action proxy with
  min-redundancy selection.
* VLA-Cache: temporal static-token detection plus task-relevance filtering.
  In the original implementation static tokens reuse KV cache; here we expose
  the comparable pre-LLM token-removal variant for our evaluation framework.
* SpecPrune-VLA: global history + local semantic evidence + dynamic-token
  protection with a lightweight action-aware weighting signal.
* VLA-ADP: action-aware dynamic pruning adapted to pre-LLM deletion.  The
  original code gates QK pruning from end-effector motion; here we use the same
  motion state as a lightweight controller over semantic/dynamic scores and
  view budget split while still returning a fixed-budget visual-token mask.

中文说明：
这些 selector 都是 training-free，不需要额外训练，也不使用我们的 Gate。
它们统一输出固定预算 bool mask，用于在 OpenVLA-OFT 的 LLM forward 前真实
删除 visual tokens。这样后续 LIBERO 在线测评的接口和我们现有方法完全一致。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from causal_pruning.common.anchors import geometric_anchor_scores, semantic_anchor_scores
from causal_pruning.common.masks import target_keep_count


def _normalize01_np(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return x
    lo = float(x.min())
    hi = float(x.max())
    if hi - lo < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def _top_ratio_mask(scores: np.ndarray, ratio: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    n = int(scores.size)
    k = max(1, min(n, int(round(n * float(ratio)))))
    idx = np.argpartition(-scores, k - 1)[:k]
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return mask


def _topk_mask_exact(scores: np.ndarray, k: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    n = int(scores.size)
    k = max(0, min(n, int(k)))
    mask = np.zeros(n, dtype=bool)
    if k <= 0:
        return mask
    if k >= n:
        mask[:] = True
        return mask
    idx = np.argpartition(-scores, k - 1)[:k]
    mask[idx] = True
    return mask


def _view_bounded_topk(
    scores: np.ndarray,
    k: int,
    cam_ids: np.ndarray | None,
    *,
    min_view_share: float = 0.0,
    max_view_share: float = 1.0,
) -> np.ndarray:
    """Top-K with optional camera floor/cap and exact total budget."""
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    n = int(scores.size)
    k = max(0, min(n, int(k)))
    if cam_ids is None or min_view_share <= 0.0 and max_view_share >= 1.0:
        return _topk_mask_exact(scores, k)

    cam_ids = np.asarray(cam_ids).reshape(-1)
    cams = sorted(set(cam_ids.tolist()))
    if len(cams) <= 1:
        return _topk_mask_exact(scores, k)
    groups = {cam: np.where(cam_ids == cam)[0] for cam in cams}
    floors = {cam: min(groups[cam].size, int(np.floor(k * float(min_view_share)))) for cam in cams}
    caps = {cam: min(groups[cam].size, max(floors[cam], int(np.ceil(k * float(max_view_share))))) for cam in cams}
    if sum(floors.values()) > k:
        floors = {cam: 0 for cam in cams}
    if sum(caps.values()) < k:
        caps = {cam: groups[cam].size for cam in cams}

    selected: set[int] = set()
    counts = {cam: 0 for cam in cams}
    for cam in cams:
        idx = groups[cam]
        kk = min(idx.size, floors[cam])
        if kk > 0:
            loc = idx[np.argpartition(-scores[idx], kk - 1)[:kk]]
            selected.update(int(x) for x in loc.tolist())
            counts[cam] = int(kk)
    for token_idx in np.argsort(-scores).tolist():
        if len(selected) >= k:
            break
        if token_idx in selected:
            continue
        cam = int(cam_ids[token_idx])
        if counts.get(cam, 0) >= caps.get(cam, 0):
            continue
        selected.add(int(token_idx))
        counts[cam] = counts.get(cam, 0) + 1
    if len(selected) < k:
        for token_idx in np.argsort(-scores).tolist():
            if token_idx not in selected:
                selected.add(int(token_idx))
                if len(selected) >= k:
                    break
    chosen = np.fromiter(selected, dtype=np.int64)
    if chosen.size > k:
        chosen = chosen[np.argpartition(-scores[chosen], k - 1)[:k]]
    mask = np.zeros(n, dtype=bool)
    mask[chosen] = True
    return mask


def _feature_similarity_to_prev(token_features: torch.Tensor, prev_features: torch.Tensor | None) -> np.ndarray:
    if prev_features is None or prev_features.shape != token_features.shape:
        return np.zeros(int(token_features.shape[1]), dtype=np.float32)
    with torch.no_grad():
        cur = F.normalize(token_features.detach().float()[0], dim=-1)
        prev = F.normalize(prev_features.detach().float()[0].to(cur.device), dim=-1)
        sim = (cur * prev).sum(dim=-1).detach().cpu().numpy().astype(np.float32)
    return _normalize01_np(sim)


def _diverse_select_mask(
    token_features: torch.Tensor,
    scores: np.ndarray,
    k: int,
    *,
    candidate_ratio: float = 2.0,
    lambda_redundancy: float = 0.05,
) -> np.ndarray:
    """Small MMR/min-redundancy selector for VLA-Pruner-style reproduction."""
    scores_np = _normalize01_np(scores)
    n = int(scores_np.size)
    k = max(0, min(n, int(k)))
    if k <= 0:
        return np.zeros(n, dtype=bool)
    if k >= n or lambda_redundancy <= 0:
        return _topk_mask_exact(scores_np, k)
    cand_k = max(k, min(n, int(round(k * float(candidate_ratio)))))
    cand = np.argpartition(-scores_np, cand_k - 1)[:cand_k]
    with torch.no_grad():
        feat = F.normalize(token_features.detach().float()[0, cand], dim=-1)
        sim = feat @ feat.T
        base = torch.as_tensor(scores_np[cand], device=feat.device, dtype=torch.float32)
        selected_local: list[int] = []
        available = torch.ones(cand_k, dtype=torch.bool, device=feat.device)
        for _ in range(k):
            if not selected_local:
                local = int(torch.argmax(base).item())
            else:
                sel = torch.as_tensor(selected_local, device=feat.device, dtype=torch.long)
                red = sim[:, sel].max(dim=1).values
                mmr = base - float(lambda_redundancy) * red
                mmr = mmr.masked_fill(~available, -torch.inf)
                local = int(torch.argmax(mmr).item())
            selected_local.append(local)
            available[local] = False
    chosen = cand[np.asarray(selected_local, dtype=np.int64)]
    mask = np.zeros(n, dtype=bool)
    mask[chosen] = True
    return mask


@dataclass
class VLAPrunerConfig:
    temporal_gamma: float = 0.80
    semantic_weight: float = 0.55
    action_weight: float = 0.45
    candidate_ratio: float = 2.0
    lambda_redundancy: float = 0.05
    min_view_share: float = 0.0
    max_view_share: float = 1.0


class VLAPrunerState:
    def __init__(self):
        self.action_proxy_scores: np.ndarray | None = None
        self.official_action_hist = deque(maxlen=3)

    def reset(self) -> None:
        self.action_proxy_scores = None
        self.official_action_hist.clear()

    def configure_official_history(self, maxlen: int) -> None:
        maxlen = max(1, int(maxlen))
        if self.official_action_hist.maxlen != maxlen:
            old = list(self.official_action_hist)[-maxlen:]
            self.official_action_hist = deque(old, maxlen=maxlen)

    def update_official_history(self, scores: np.ndarray | torch.Tensor | None, maxlen: int) -> None:
        self.configure_official_history(maxlen)
        if scores is None:
            return
        if torch.is_tensor(scores):
            scores = scores.detach().float().cpu().numpy()
        arr = np.asarray(scores, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            self.official_action_hist.append(arr)

    def official_historical_scores(self, decay: float, maxlen: int) -> np.ndarray | None:
        self.configure_official_history(maxlen)
        if len(self.official_action_hist) < self.official_action_hist.maxlen:
            return None
        weights = np.asarray(
            [float(decay) ** i for i in range(len(self.official_action_hist))],
            dtype=np.float32,
        )
        acc = np.zeros_like(self.official_action_hist[0], dtype=np.float32)
        for w, scores in zip(weights, reversed(self.official_action_hist)):
            acc += float(w) * np.asarray(scores, dtype=np.float32)
        return acc / max(float(weights.sum()), 1e-8)


def vla_pruner_select_mask(
    *,
    projected_vision: torch.Tensor,
    instr_embed: torch.Tensor,
    keep_ratio: float,
    cam_ids: np.ndarray | None,
    state: VLAPrunerState,
    reset: bool = False,
    config: VLAPrunerConfig | None = None,
) -> tuple[np.ndarray, dict]:
    """VLA-Pruner-style dual-objective temporal-aware token pruning."""
    cfg = config or VLAPrunerConfig()
    if reset:
        state.reset()
    n_vis = int(projected_vision.shape[1])
    sem = _normalize01_np(semantic_anchor_scores(projected_vision, instr_embed, n_vis))
    if state.action_proxy_scores is None or state.action_proxy_scores.size != n_vis:
        action_proxy = sem.copy()
    else:
        action_proxy = _normalize01_np(state.action_proxy_scores)
    fused = _normalize01_np(float(cfg.semantic_weight) * sem + float(cfg.action_weight) * action_proxy)
    k = target_keep_count(n_vis, keep_ratio, cam_ids)
    mask = _diverse_select_mask(
        projected_vision[:, :n_vis],
        fused,
        k,
        candidate_ratio=float(cfg.candidate_ratio),
        lambda_redundancy=float(cfg.lambda_redundancy),
    )
    if cam_ids is not None and (cfg.min_view_share > 0.0 or cfg.max_view_share < 1.0):
        # If view bounds are requested, use the fused score for a safe exact-budget correction.
        bounded = _view_bounded_topk(
            fused + 0.05 * mask.astype(np.float32),
            k,
            cam_ids,
            min_view_share=float(cfg.min_view_share),
            max_view_share=float(cfg.max_view_share),
        )
        mask = bounded
    state.action_proxy_scores = _normalize01_np(float(cfg.temporal_gamma) * action_proxy + (1.0 - float(cfg.temporal_gamma)) * sem)
    return mask, {
        "mode": "vla_pruner",
        "kept_tokens": int(mask.sum()),
        "target_keep_tokens": int(k),
        "semantic_weight": float(cfg.semantic_weight),
        "action_weight": float(cfg.action_weight),
        "lambda_redundancy": float(cfg.lambda_redundancy),
    }


@dataclass
class VLACacheConfig:
    static_similarity_threshold: float = 0.85
    task_top_ratio: float = 0.30
    semantic_weight: float = 0.65
    dynamic_weight: float = 0.35
    min_view_share: float = 0.0
    max_view_share: float = 1.0


class VLACacheState:
    def __init__(self):
        self.prev_features: torch.Tensor | None = None

    def reset(self) -> None:
        self.prev_features = None


def vla_cache_prune_select_mask(
    *,
    projected_vision: torch.Tensor,
    instr_embed: torch.Tensor,
    keep_ratio: float,
    cam_ids: np.ndarray | None,
    state: VLACacheState,
    reset: bool = False,
    config: VLACacheConfig | None = None,
) -> tuple[np.ndarray, dict]:
    """VLA-Cache-inspired static-token filtering as pre-LLM pruning."""
    cfg = config or VLACacheConfig()
    if reset:
        state.reset()
    n_vis = int(projected_vision.shape[1])
    sem = _normalize01_np(semantic_anchor_scores(projected_vision, instr_embed, n_vis))
    sim = _feature_similarity_to_prev(projected_vision[:, :n_vis], state.prev_features)
    static = sim >= float(cfg.static_similarity_threshold)
    task = _top_ratio_mask(sem, float(cfg.task_top_ratio))
    # Original VLA-Cache reuses static non-task tokens.  In our fixed pruning
    # framework, those tokens receive lower keep scores; task-relevant static
    # tokens are protected.
    dynamic_score = 1.0 - sim
    score = float(cfg.semantic_weight) * sem + float(cfg.dynamic_weight) * dynamic_score
    score = score + 0.20 * task.astype(np.float32) - 0.20 * np.logical_and(static, ~task).astype(np.float32)
    score = _normalize01_np(score)
    k = target_keep_count(n_vis, keep_ratio, cam_ids)
    mask = _view_bounded_topk(
        score,
        k,
        cam_ids,
        min_view_share=float(cfg.min_view_share),
        max_view_share=float(cfg.max_view_share),
    )
    state.prev_features = projected_vision[:, :n_vis].detach().float().cpu()
    return mask, {
        "mode": "vla_cache_prune",
        "kept_tokens": int(mask.sum()),
        "target_keep_tokens": int(k),
        "static_tokens": int(static.sum()),
        "task_tokens": int(task.sum()),
        "static_non_task_tokens": int(np.logical_and(static, ~task).sum()),
    }


@dataclass
class VLAADPConfig:
    semantic_weight: float = 0.65
    dynamic_weight: float = 0.35
    speed_threshold: float = 0.03
    speed_scale: float = 20.0
    motion_gamma: float = 0.75
    active_dynamic_boost: float = 0.35
    min_view_share: float = 0.0
    max_view_share: float = 1.0


class VLAADPState:
    def __init__(self):
        self.prev_features: torch.Tensor | None = None
        self.prev_proprio: np.ndarray | None = None
        self.motion_state: float = 0.0

    def reset(self) -> None:
        self.prev_features = None
        self.prev_proprio = None
        self.motion_state = 0.0


def _proprio_speed(proprio: np.ndarray | None, prev_proprio: np.ndarray | None) -> float:
    if proprio is None or prev_proprio is None:
        return 0.0
    p = np.asarray(proprio, dtype=np.float32).reshape(-1)
    q = np.asarray(prev_proprio, dtype=np.float32).reshape(-1)
    m = min(p.size, q.size)
    if m <= 0:
        return 0.0
    return float(np.linalg.norm(p[:m] - q[:m]) / np.sqrt(m))


def _view_mass_bounded_topk(
    scores: np.ndarray,
    k: int,
    cam_ids: np.ndarray | None,
    *,
    min_view_share: float = 0.0,
    max_view_share: float = 1.0,
) -> np.ndarray:
    """Allocate the fixed total budget across cameras by normalized score mass."""
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    n = int(scores.size)
    k = max(0, min(n, int(k)))
    if cam_ids is None or k <= 0:
        return _topk_mask_exact(scores, k)
    cam_ids = np.asarray(cam_ids).reshape(-1)
    cams = sorted(set(cam_ids.tolist()))
    if len(cams) <= 1:
        return _topk_mask_exact(scores, k)

    pos_scores = np.maximum(scores, 0.0)
    masses = []
    groups = {}
    for cam in cams:
        idx = np.where(cam_ids == cam)[0]
        groups[cam] = idx
        masses.append(float(pos_scores[idx].sum()) + 1e-6)
    masses = np.asarray(masses, dtype=np.float32)
    raw = masses / max(float(masses.sum()), 1e-8)
    min_count = np.asarray([min(groups[cam].size, int(np.floor(k * min_view_share))) for cam in cams], dtype=np.int64)
    max_count = np.asarray([min(groups[cam].size, max(int(min_count[i]), int(np.ceil(k * max_view_share)))) for i, cam in enumerate(cams)], dtype=np.int64)
    if int(min_count.sum()) > k:
        min_count[:] = 0
    if int(max_count.sum()) < k:
        max_count = np.asarray([groups[cam].size for cam in cams], dtype=np.int64)

    remaining = k - int(min_count.sum())
    alloc_float = raw * max(remaining, 0)
    extra = np.floor(alloc_float).astype(np.int64)
    counts = np.minimum(max_count, min_count + extra)
    # Exact rounding with highest fractional mass first, respecting caps.
    deficit = k - int(counts.sum())
    frac_order = np.argsort(-(alloc_float - np.floor(alloc_float)))
    while deficit > 0:
        progressed = False
        for j in frac_order.tolist():
            if counts[j] < max_count[j]:
                counts[j] += 1
                deficit -= 1
                progressed = True
                if deficit <= 0:
                    break
        if not progressed:
            break
    while int(counts.sum()) > k:
        j = int(np.argmax(counts - min_count))
        if counts[j] <= min_count[j]:
            break
        counts[j] -= 1

    mask = np.zeros(n, dtype=bool)
    for count, cam in zip(counts.tolist(), cams):
        idx = groups[cam]
        kk = max(0, min(idx.size, int(count)))
        if kk > 0:
            local = idx[np.argpartition(-scores[idx], kk - 1)[:kk]]
            mask[local] = True
    if int(mask.sum()) != k:
        # Last resort exact correction without changing the method contract.
        mask = _topk_mask_exact(scores + 0.05 * mask.astype(np.float32), k)
    return mask


def vla_adp_select_mask(
    *,
    projected_vision: torch.Tensor,
    instr_embed: torch.Tensor,
    proprio: np.ndarray | None,
    keep_ratio: float,
    cam_ids: np.ndarray | None,
    state: VLAADPState,
    reset: bool = False,
    config: VLAADPConfig | None = None,
) -> tuple[np.ndarray, dict]:
    """VLA-ADP-style action-aware dynamic pruning as pre-LLM token deletion.

    官方 VLA-ADP 用末端执行器运动状态控制 QK pruning 是否/如何启用。
    为了和我们的真实 LLM 前删 token 评测对齐，这里保留其核心思想：
    运动越强，越提高 dynamic evidence 权重；运动越稳定，越偏向语言相关性。
    总 token budget K 始终不变，只改变保留哪些 token 以及视角预算如何分配。
    """
    cfg = config or VLAADPConfig()
    if reset:
        state.reset()
    n_vis = int(projected_vision.shape[1])
    sem = _normalize01_np(semantic_anchor_scores(projected_vision, instr_embed, n_vis))
    dynamic = 1.0 - _feature_similarity_to_prev(projected_vision[:, :n_vis], state.prev_features)
    dynamic = _normalize01_np(dynamic)
    speed = _proprio_speed(proprio, state.prev_proprio)
    instant_motion = 1.0 / (1.0 + np.exp(-float(cfg.speed_scale) * (speed - float(cfg.speed_threshold))))
    motion_state = float(cfg.motion_gamma) * float(state.motion_state) + (1.0 - float(cfg.motion_gamma)) * float(instant_motion)

    sw = float(cfg.semantic_weight) * (1.0 - 0.40 * motion_state)
    dw = float(cfg.dynamic_weight) * (1.0 + float(cfg.active_dynamic_boost) * motion_state)
    score = _normalize01_np(sw * sem + dw * dynamic)
    k = target_keep_count(n_vis, keep_ratio, cam_ids)
    mask = _view_mass_bounded_topk(
        score,
        k,
        cam_ids,
        min_view_share=float(cfg.min_view_share),
        max_view_share=float(cfg.max_view_share),
    )
    state.prev_features = projected_vision[:, :n_vis].detach().float().cpu()
    state.prev_proprio = None if proprio is None else np.asarray(proprio, dtype=np.float32).reshape(-1).copy()
    state.motion_state = motion_state
    return mask, {
        "mode": "vla_adp",
        "kept_tokens": int(mask.sum()),
        "target_keep_tokens": int(k),
        "proprio_speed": float(speed),
        "motion_state": float(motion_state),
        "semantic_weight_effective": float(sw),
        "dynamic_weight_effective": float(dw),
    }


@dataclass
class SpecPruneConfig:
    global_gamma: float = 0.85
    global_weight: float = 0.45
    local_weight: float = 0.40
    dynamic_weight: float = 0.15
    geometry_weight: float = 0.05
    speed_threshold: float = 0.03
    speed_scale: float = 20.0
    candidate_ratio: float = 2.0
    lambda_redundancy: float = 0.03
    min_view_share: float = 0.0
    max_view_share: float = 1.0


class SpecPruneState:
    def __init__(self):
        self.global_scores: np.ndarray | None = None
        self.prev_features: torch.Tensor | None = None
        self.prev_proprio: np.ndarray | None = None

    def reset(self) -> None:
        self.global_scores = None
        self.prev_features = None
        self.prev_proprio = None


def specprune_select_mask(
    *,
    projected_vision: torch.Tensor,
    instr_embed: torch.Tensor,
    images: list[np.ndarray],
    proprio: np.ndarray | None,
    keep_ratio: float,
    cam_ids: np.ndarray | None,
    state: SpecPruneState,
    reset: bool = False,
    config: SpecPruneConfig | None = None,
) -> tuple[np.ndarray, dict]:
    """SpecPrune-VLA-inspired static/global + local + dynamic selector."""
    cfg = config or SpecPruneConfig()
    if reset:
        state.reset()
    n_vis = int(projected_vision.shape[1])
    local = _normalize01_np(semantic_anchor_scores(projected_vision, instr_embed, n_vis))
    geo = _normalize01_np(geometric_anchor_scores(images, n_vis))
    dynamic = 1.0 - _feature_similarity_to_prev(projected_vision[:, :n_vis], state.prev_features)
    dynamic = _normalize01_np(dynamic)
    if state.global_scores is None or state.global_scores.size != n_vis:
        global_scores = local.copy()
    else:
        global_scores = _normalize01_np(state.global_scores)

    speed = 0.0
    if proprio is not None and state.prev_proprio is not None:
        p = np.asarray(proprio, dtype=np.float32).reshape(-1)
        q = np.asarray(state.prev_proprio, dtype=np.float32).reshape(-1)
        m = min(p.size, q.size)
        if m > 0:
            speed = float(np.linalg.norm(p[:m] - q[:m]) / np.sqrt(m))
    # Controller: when motion/proprio changes are stronger, trust local/dynamic
    # evidence more; when consecutive actions are stable, trust global history.
    ctrl = 1.0 / (1.0 + np.exp(-float(cfg.speed_scale) * (speed - float(cfg.speed_threshold))))
    gw = float(cfg.global_weight) * (1.0 - 0.5 * ctrl)
    lw = float(cfg.local_weight) * (0.75 + 0.5 * ctrl)
    dw = float(cfg.dynamic_weight) * (0.75 + 0.5 * ctrl)
    score = _normalize01_np(gw * global_scores + lw * local + dw * dynamic + float(cfg.geometry_weight) * geo)
    k = target_keep_count(n_vis, keep_ratio, cam_ids)
    mask = _diverse_select_mask(
        projected_vision[:, :n_vis],
        score,
        k,
        candidate_ratio=float(cfg.candidate_ratio),
        lambda_redundancy=float(cfg.lambda_redundancy),
    )
    if cam_ids is not None and (cfg.min_view_share > 0.0 or cfg.max_view_share < 1.0):
        mask = _view_bounded_topk(
            score + 0.05 * mask.astype(np.float32),
            k,
            cam_ids,
            min_view_share=float(cfg.min_view_share),
            max_view_share=float(cfg.max_view_share),
        )
    state.global_scores = _normalize01_np(float(cfg.global_gamma) * global_scores + (1.0 - float(cfg.global_gamma)) * local)
    state.prev_features = projected_vision[:, :n_vis].detach().float().cpu()
    state.prev_proprio = None if proprio is None else np.asarray(proprio, dtype=np.float32).reshape(-1).copy()
    return mask, {
        "mode": "specprune_vla",
        "kept_tokens": int(mask.sum()),
        "target_keep_tokens": int(k),
        "controller": float(ctrl),
        "proprio_speed": float(speed),
        "global_weight_effective": float(gw),
        "local_weight_effective": float(lw),
        "dynamic_weight_effective": float(dw),
    }
