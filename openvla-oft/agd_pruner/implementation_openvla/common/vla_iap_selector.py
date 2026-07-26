"""Training-free VLA-IAP style selector for OpenVLA-OFT pruning.

This is a faithful engineering approximation of VLA-IAP's core idea:
semantic, motion and geometric priors are computed online, then an
interaction-aligned dynamic strategy switches between conservative filtering
and aggressive interaction-region pruning according to semantic-motion IoU.

中文说明：
这个模块复现 VLA-IAP 的 training-free 思路，重点不是训练 Gate，而是用
当前 forward 中可直接获得的轻量证据来选择视觉 token：

* Semantic prior：视觉 token 与语言指令 embedding 的相似度。
* Motion prior：当前帧和上一帧的差分，并带一个短期历史累积。
* Geometric prior：Sobel-like 边缘强度，保护物体边界和接触结构。
* Dynamic strategy：根据 semantic mask 与 motion mask 的 IoU 判断当前是否
  已经进入交互对齐阶段。IoU 低时保守，只过滤明显背景；IoU 高时更聚焦
  semantic-motion union 区域。

所有选择都保持固定总预算 K，并发生在 LLM forward 之前，因此仍是真删除
visual tokens。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from causal_pruning.common.anchors import (
    geometric_anchor_scores,
    semantic_anchor_scores,
)
from causal_pruning.common.masks import target_keep_count


@dataclass
class VLAIAPConfig:
    # 语义/运动 mask 用于计算 IoU 和 interaction union。论文里这类阈值是
    # 动态策略的核心；这里用 top-ratio 近似 heatmap threshold，便于跨 suite 稳定。
    semantic_top_ratio: float = 0.35
    motion_top_ratio: float = 0.35
    geometric_top_ratio: float = 0.20

    # Semantic-Motion IoU 高于该阈值，认为语义目标和运动区域已经对齐，
    # 进入更激进的 interaction-region pruning；否则使用保守模式。
    iou_threshold: float = 0.20

    # Motion prior 的历史累积。越大越平滑，但第一阶段响应会慢一些。
    motion_decay: float = 0.80

    # 三类先验的分数组合权重。低 IoU / 高 IoU 分别使用不同配比。
    conservative_semantic_weight: float = 0.55
    conservative_motion_weight: float = 0.15
    conservative_geometry_weight: float = 0.30
    aggressive_semantic_weight: float = 0.50
    aggressive_motion_weight: float = 0.35
    aggressive_geometry_weight: float = 0.15
    union_bonus: float = 0.20
    geometry_bonus: float = 0.08

    # 可选双视角预算保护。VLA-IAP 原意是动态选择 interaction tokens；
    # 在 OpenVLA-OFT 双视角设置下，给一个很轻的 floor/cap 可以避免 wrist/global
    # 任一视角被完全删空。设为 0/1 即等价于纯全局选择。
    min_view_share: float = 0.15
    max_view_share: float = 0.85


class VLAIAPState:
    """Per-stream state for motion history."""

    def __init__(self):
        self.prev_images: list[np.ndarray] | None = None
        self.motion_history: np.ndarray | None = None

    def reset(self) -> None:
        self.prev_images = None
        self.motion_history = None


def _normalize01(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return x
    lo = float(x.min())
    hi = float(x.max())
    if hi - lo < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def _to_gray(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 2:
        return img.astype(np.float32)
    img = img.astype(np.float32)
    if img.shape[-1] >= 3:
        return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    return img[..., 0]


def _resize_nearest_2d(values: np.ndarray, h: int, w: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.shape == (h, w):
        return values
    yy = np.linspace(0, max(0, values.shape[0] - 1), h).round().astype(np.int64)
    xx = np.linspace(0, max(0, values.shape[1] - 1), w).round().astype(np.int64)
    return values[np.ix_(yy, xx)].astype(np.float32)


def _grid_shape(n: int) -> tuple[int, int]:
    h = int(round(np.sqrt(max(1, int(n)))))
    w = int(np.ceil(int(n) / max(1, h)))
    if h * w < int(n):
        h += 1
    return h, w


def _pool_to_grid(values: np.ndarray, n_tokens: int) -> np.ndarray:
    gh, gw = _grid_shape(int(n_tokens))
    values = np.asarray(values, dtype=np.float32)
    h, w = values.shape[:2]
    if h < gh or w < gw:
        return _resize_nearest_2d(values, gh, gw).reshape(-1)[:n_tokens].astype(np.float32)
    ys = np.linspace(0, h, gh + 1).round().astype(np.int64)
    xs = np.linspace(0, w, gw + 1).round().astype(np.int64)
    pooled = np.zeros((gh, gw), dtype=np.float32)
    for y in range(gh):
        for x in range(gw):
            patch = values[ys[y] : max(ys[y + 1], ys[y] + 1), xs[x] : max(xs[x + 1], xs[x] + 1)]
            pooled[y, x] = float(patch.mean()) if patch.size else 0.0
    return pooled.reshape(-1)[:n_tokens].astype(np.float32)


def _tokens_per_image(n_vis: int, n_images: int) -> list[int]:
    n_images = max(1, int(n_images))
    base = int(n_vis) // n_images
    out = [base for _ in range(n_images)]
    for i in range(int(n_vis) - base * n_images):
        out[i] += 1
    return out


def motion_history_scores(
    images: list[np.ndarray],
    state: VLAIAPState,
    n_vis: int,
    *,
    motion_decay: float = 0.80,
) -> np.ndarray:
    """Frame-difference motion prior with short history accumulation."""
    n_per_image = _tokens_per_image(n_vis, len(images))
    if state.prev_images is None or len(state.prev_images) != len(images):
        state.prev_images = [np.asarray(x).copy() for x in images]
        state.motion_history = np.zeros(int(n_vis), dtype=np.float32)
        return state.motion_history.copy()

    pieces: list[np.ndarray] = []
    for img, prev, n_tok in zip(images, state.prev_images, n_per_image):
        cur = _to_gray(np.asarray(img))
        old = _to_gray(np.asarray(prev))
        if cur.shape != old.shape:
            old = _resize_nearest_2d(old, cur.shape[0], cur.shape[1])
        diff = np.abs(cur.astype(np.float32) - old.astype(np.float32))
        pieces.append(_pool_to_grid(diff, n_tok))
    state.prev_images = [np.asarray(x).copy() for x in images]
    current = _normalize01(np.concatenate(pieces, axis=0)[:n_vis])
    if state.motion_history is None or state.motion_history.size != current.size:
        state.motion_history = current
    else:
        state.motion_history = float(motion_decay) * state.motion_history + (1.0 - float(motion_decay)) * current
    return _normalize01(state.motion_history)


def _top_ratio_mask(scores: np.ndarray, ratio: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    n = int(scores.size)
    k = max(1, min(n, int(round(n * float(ratio)))))
    idx = np.argpartition(-scores, k - 1)[:k]
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return mask


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool).reshape(-1)
    b = np.asarray(b, dtype=bool).reshape(-1)
    union = int(np.logical_or(a, b).sum())
    if union <= 0:
        return 0.0
    return float(np.logical_and(a, b).sum()) / float(union)


def _select_with_view_bounds(
    scores: np.ndarray,
    k: int,
    cam_ids: np.ndarray | None,
    *,
    min_view_share: float,
    max_view_share: float,
) -> np.ndarray:
    """Top-K with optional camera floor/cap, preserving exact total budget."""
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    n = int(scores.size)
    k = max(0, min(n, int(k)))
    mask = np.zeros(n, dtype=bool)
    if k <= 0:
        return mask
    if k >= n:
        mask[:] = True
        return mask
    if cam_ids is None:
        idx = np.argpartition(-scores, k - 1)[:k]
        mask[idx] = True
        return mask

    cam_ids = np.asarray(cam_ids).reshape(-1)
    cams = sorted(set(cam_ids.tolist()))
    if len(cams) <= 1 or float(min_view_share) <= 0.0 and float(max_view_share) >= 1.0:
        idx = np.argpartition(-scores, k - 1)[:k]
        mask[idx] = True
        return mask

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
    mask[chosen] = True
    return mask


def vla_iap_select_mask(
    *,
    projected_vision,
    instr_embed,
    images: list[np.ndarray],
    keep_ratio: float,
    cam_ids: np.ndarray | None,
    state: VLAIAPState,
    reset: bool = False,
    config: VLAIAPConfig | None = None,
) -> tuple[np.ndarray, dict]:
    """Return a fixed-budget VLA-IAP style keep mask and debug info."""
    cfg = config or VLAIAPConfig()
    n_vis = int(projected_vision.shape[1])
    if reset:
        state.reset()

    sem = _normalize01(semantic_anchor_scores(projected_vision, instr_embed, n_vis))
    mot = motion_history_scores(images, state, n_vis, motion_decay=cfg.motion_decay)
    geo = _normalize01(geometric_anchor_scores(images, n_vis))

    sem_mask = _top_ratio_mask(sem, cfg.semantic_top_ratio)
    mot_mask = _top_ratio_mask(mot, cfg.motion_top_ratio)
    geo_mask = _top_ratio_mask(geo, cfg.geometric_top_ratio)
    sm_iou = _iou(sem_mask, mot_mask)
    interaction_mask = np.logical_or(sem_mask, mot_mask)

    if sm_iou >= float(cfg.iou_threshold):
        mode = "aggressive"
        scores = (
            float(cfg.aggressive_semantic_weight) * sem
            + float(cfg.aggressive_motion_weight) * mot
            + float(cfg.aggressive_geometry_weight) * geo
            + float(cfg.union_bonus) * interaction_mask.astype(np.float32)
            + float(cfg.geometry_bonus) * geo_mask.astype(np.float32)
        )
    else:
        mode = "conservative"
        # Low IoU means semantic target and motion evidence are not aligned yet.
        # Following VLA-IAP's conservative mode, avoid relying too much on motion;
        # only remove obvious background by ranking semantic + geometry higher.
        scores = (
            float(cfg.conservative_semantic_weight) * sem
            + float(cfg.conservative_motion_weight) * mot
            + float(cfg.conservative_geometry_weight) * geo
            + 0.5 * float(cfg.geometry_bonus) * geo_mask.astype(np.float32)
        )

    scores = _normalize01(scores)
    k = target_keep_count(n_vis, keep_ratio, cam_ids)
    mask = _select_with_view_bounds(
        scores,
        k,
        cam_ids,
        min_view_share=float(cfg.min_view_share),
        max_view_share=float(cfg.max_view_share),
    )
    info = {
        "mode": mode,
        "semantic_motion_iou": float(sm_iou),
        "semantic_mask_tokens": int(sem_mask.sum()),
        "motion_mask_tokens": int(mot_mask.sum()),
        "geometric_mask_tokens": int(geo_mask.sum()),
        "interaction_tokens": int(interaction_mask.sum()),
        "kept_tokens": int(mask.sum()),
        "target_keep_tokens": int(k),
        "min_view_share": float(cfg.min_view_share),
        "max_view_share": float(cfg.max_view_share),
    }
    if cam_ids is not None:
        cam_ids_np = np.asarray(cam_ids).reshape(-1)
        info["view_kept"] = {
            str(int(cam)): int(mask[cam_ids_np == cam].sum()) for cam in sorted(set(cam_ids_np.tolist()))
        }
    return mask, info
