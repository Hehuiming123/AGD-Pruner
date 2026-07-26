"""Training-free anchor priors for causal token pruning.

The causal Gate remains the primary ranker.  Semantic, motion, and geometric
signals are optional protection anchors that reserve a small part of the same
per-camera keep budget and then fill/trim by the causal ranking.

中文说明：
这个文件实现的是“无需训练”的辅助 anchor 信号。它们不是主排序器，
而是给 causal Gate 做保护性补充：

* Semantic anchor：语言指令和视觉 token 的相似度，保护任务语义目标。
* Motion anchor：相邻帧差分，保护正在变化/交互的区域。
* Geometric anchor：边缘/结构强度，保护物体边界和接触结构。

重要约束：
所有 anchor 都在同一个固定 token budget 内工作。也就是说，anchor
只改变保留集合的组成，不额外增加保留 token 数。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from causal_pruning.common.masks import grid_shape


@dataclass
class AnchorState:
    """State for online motion anchors."""

    # motion anchor 需要上一帧图像才能计算帧差，所以在线时为每条 rollout 保存 prev_images。
    prev_images: list[np.ndarray] | None = None

    def reset(self) -> None:
        # 新 episode 开始时必须清空，否则上一条轨迹的帧差会污染当前轨迹。
        self.prev_images = None


def _normalize01(x: np.ndarray) -> np.ndarray:
    # 把任意 anchor 分数归一化到 [0, 1]，便于和 causal score/bonus 组合。
    # 如果整张图分数完全一样，则返回全 0，避免无意义地引入偏置。
    x = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return x
    lo = float(np.min(x))
    hi = float(np.max(x))
    if hi - lo < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def _to_gray(image: np.ndarray) -> np.ndarray:
    # motion/geometry 都只需要亮度变化或边缘强度，因此先转灰度。
    img = np.asarray(image)
    if img.ndim == 2:
        return img.astype(np.float32)
    img = img.astype(np.float32)
    if img.shape[-1] >= 3:
        return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    return img[..., 0]


def _resize_nearest_2d(values: np.ndarray, h: int, w: int) -> np.ndarray:
    # 简单最近邻 resize，用于对齐不同相机或不同预处理尺寸的灰度/差分图。
    values = np.asarray(values, dtype=np.float32)
    if values.shape == (h, w):
        return values
    yy = np.linspace(0, max(0, values.shape[0] - 1), h).round().astype(np.int64)
    xx = np.linspace(0, max(0, values.shape[1] - 1), w).round().astype(np.int64)
    return values[np.ix_(yy, xx)].astype(np.float32)


def _pool_to_grid(values: np.ndarray, n_tokens: int) -> np.ndarray:
    """Average-pool an image map into the visual-token grid."""
    # OpenVLA-OFT 的视觉 token 是 patch/grid 级别的。
    # semantic/motion/geometry 得到的是图像级 heatmap，需要池化到 token 网格，
    # 这样每个视觉 token 都有一个对应 anchor score。
    gh, gw = grid_shape(int(n_tokens))
    values = np.asarray(values, dtype=np.float32)
    h, w = values.shape[:2]
    if h < gh or w < gw:
        pooled = _resize_nearest_2d(values, gh, gw)
        return pooled.reshape(-1)[:n_tokens].astype(np.float32)
    ys = np.linspace(0, h, gh + 1).round().astype(np.int64)
    xs = np.linspace(0, w, gw + 1).round().astype(np.int64)
    pooled = np.zeros((gh, gw), dtype=np.float32)
    for y in range(gh):
        for x in range(gw):
            patch = values[ys[y] : max(ys[y + 1], ys[y] + 1), xs[x] : max(xs[x + 1], xs[x] + 1)]
            pooled[y, x] = float(patch.mean()) if patch.size else 0.0
    return pooled.reshape(-1)[:n_tokens].astype(np.float32)


def _tokens_per_image(n_vis: int, n_images: int) -> list[int]:
    # 将总视觉 token 数分配到多张输入图像/多个相机。
    # 当前 LIBERO 通常是两个视角，OpenVLA-OFT 为每个视角产生一段连续视觉 token。
    n_images = max(1, int(n_images))
    base = int(n_vis) // n_images
    out = [base for _ in range(n_images)]
    for i in range(int(n_vis) - base * n_images):
        out[i] += 1
    return out


def semantic_anchor_scores(projected_vision, instr_embed, n_vis: int) -> np.ndarray:
    """Cosine similarity between LM-before vision tokens and instruction embedding."""
    # 语义 anchor 的直觉：
    # 如果某个视觉 token 的 LM-before 表征与指令 embedding 更接近，
    # 它更可能对应语言目标或任务相关物体，应在高剪枝率下得到保护。
    #
    # 注意：这里不额外跑模型，只复用当前 forward 已经有的 projected_vision
    # 和 instruction embedding，因此开销很小。
    try:
        import torch

        with torch.no_grad():
            v = projected_vision[:, :n_vis].detach().float()
            q = instr_embed.detach().float()
            if q.ndim == 3:
                q = q.mean(dim=1)
            if q.ndim == 1:
                q = q.reshape(1, -1)
            v = torch.nn.functional.normalize(v, dim=-1)
            q = torch.nn.functional.normalize(q, dim=-1).unsqueeze(1)
            scores = (v * q).sum(dim=-1)[0].detach().cpu().numpy().astype(np.float32)
        return _normalize01(scores)
    except Exception:
        return np.zeros(int(n_vis), dtype=np.float32)


def motion_anchor_scores(
    images: list[np.ndarray],
    state: AnchorState,
    n_vis: int,
) -> np.ndarray:
    """Patch-level absolute frame difference, pooled to visual-token grids."""
    # Motion anchor 的直觉：
    # 机器人操作过程中，正在移动或被操作影响的区域往往更关键。
    # 因此使用当前帧与上一帧的灰度差分，池化到 token 网格作为动态区域保护信号。
    n_per_image = _tokens_per_image(n_vis, len(images))
    if state.prev_images is None or len(state.prev_images) != len(images):
        # 第一帧没有上一帧可比较，返回全 0；从第二帧开始 motion 才生效。
        state.prev_images = [np.asarray(x).copy() for x in images]
        return np.zeros(int(n_vis), dtype=np.float32)

    pieces: list[np.ndarray] = []
    for img, prev, n_tok in zip(images, state.prev_images, n_per_image):
        cur = _to_gray(np.asarray(img))
        old = _to_gray(np.asarray(prev))
        if cur.shape != old.shape:
            old = _resize_nearest_2d(old, cur.shape[0], cur.shape[1])
        diff = np.abs(cur.astype(np.float32) - old.astype(np.float32))
        pieces.append(_pool_to_grid(diff, n_tok))
    state.prev_images = [np.asarray(x).copy() for x in images]
    return _normalize01(np.concatenate(pieces, axis=0)[:n_vis])


def geometric_anchor_scores(images: list[np.ndarray], n_vis: int) -> np.ndarray:
    """Sobel-like edge energy, pooled to visual-token grids."""
    # Geometry anchor 的直觉：
    # 物体边界、夹爪接触边缘、桌面上的关键结构通常体现在图像梯度/边缘上。
    # 这里用轻量 Sobel-like 差分近似，不引入额外视觉模型。
    n_per_image = _tokens_per_image(n_vis, len(images))
    pieces: list[np.ndarray] = []
    for img, n_tok in zip(images, n_per_image):
        gray = _to_gray(np.asarray(img))
        gx = np.zeros_like(gray, dtype=np.float32)
        gy = np.zeros_like(gray, dtype=np.float32)
        gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
        edge = np.sqrt(gx * gx + gy * gy)
        pieces.append(_pool_to_grid(edge, n_tok))
    return _normalize01(np.concatenate(pieces, axis=0)[:n_vis])


def _top_local(scores: np.ndarray, k: int) -> np.ndarray:
    # 在一个局部数组内取 top-k 下标。使用 argpartition，速度比完整排序更快。
    k = max(0, min(int(k), int(scores.size)))
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    return np.argpartition(-scores, k - 1)[:k].astype(np.int64)


def causal_anchor_mask(
    causal_scores: np.ndarray,
    keep_ratio: float,
    cam_ids: np.ndarray | None,
    *,
    semantic_scores: np.ndarray | None = None,
    motion_scores: np.ndarray | None = None,
    geometric_scores: np.ndarray | None = None,
    semantic_ratio: float = 0.0,
    motion_ratio: float = 0.0,
    geometric_ratio: float = 0.0,
    causal_seed_ratio: float | None = None,
    semantic_bonus: float = 0.03,
    motion_bonus: float = 0.03,
    geometric_bonus: float = 0.02,
    semantic_iou_threshold: float = -1.0,
    per_camera: bool = True,
) -> tuple[np.ndarray, dict[str, int]]:
    """Select final keep mask using causal ranking plus small anchor budgets.

    The exact keep budget is preserved per camera.  Anchors reserve a few slots;
    remaining or overfull cases are resolved by causal score plus a tiny anchor
    bonus, so anchors protect but do not replace the causal main ordering.
    """
    # 这是 semantic/motion/geometric anchor 的统一入口。
    #
    # 选择流程：
    # 1. 仍然按 camera 分组，每个 camera 保持与原始 Gate top-k 相同的 K。
    # 2. 先选一部分 causal seed，保证动作因果主排序一定占主体。
    # 3. 再按 semantic/motion/geometric ratio 各自加入少量 anchor token。
    # 4. 如果 anchor union 后不足 K，用 causal+bonus 排名补齐。
    # 5. 如果超过 K，仍按 causal+bonus 截断回 K。
    #
    # 因此 anchor 是“保护约束”，不是替代 causal Gate 的主信号。
    causal = np.nan_to_num(np.asarray(causal_scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    n = int(causal.size)
    keep_ratio = float(keep_ratio)
    if keep_ratio >= 1.0:
        return np.ones(n, dtype=bool), {"semantic": 0, "motion": 0, "geometric": 0}

    sem = None if semantic_scores is None else _normalize01(np.asarray(semantic_scores, dtype=np.float32).reshape(-1)[:n])
    mot = None if motion_scores is None else _normalize01(np.asarray(motion_scores, dtype=np.float32).reshape(-1)[:n])
    geo = None if geometric_scores is None else _normalize01(np.asarray(geometric_scores, dtype=np.float32).reshape(-1)[:n])

    if cam_ids is None or not per_camera:
        groups = [np.arange(n, dtype=np.int64)]
    else:
        cam_ids = np.asarray(cam_ids).reshape(-1)
        groups = [np.where(cam_ids == cam)[0] for cam in sorted(set(cam_ids.tolist()))]

    mask = np.zeros(n, dtype=bool)
    counts = {"semantic": 0, "motion": 0, "geometric": 0}
    for idx in groups:
        if idx.size == 0:
            continue
        # 每个 camera 内部的预算 k 保持固定，确保和 per-camera Gate top-k 公平比较。
        k = max(1, min(idx.size, int(round(idx.size * keep_ratio))))

        # anchor_total 表示留给辅助保护信号的预算比例。
        # causal_seed_ratio 若未显式指定，则默认 causal seed 占剩余比例。
        anchor_total = max(0.0, float(semantic_ratio) + float(motion_ratio) + float(geometric_ratio))
        c_ratio = float(causal_seed_ratio) if causal_seed_ratio is not None else max(0.0, 1.0 - anchor_total)
        k_causal = max(1, min(k, int(round(k * c_ratio))))
        selected: set[int] = set(int(x) for x in _top_local(causal[idx], k_causal).tolist())
        bonus = np.zeros(idx.size, dtype=np.float32)

        if sem is not None and semantic_ratio > 0:
            # semantic_ratio 控制语义 anchor 最多占当前 camera 预算的比例。
            kk = int(round(k * float(semantic_ratio)))
            loc = _top_local(sem[idx], kk)
            if float(semantic_iou_threshold) >= 0.0 and loc.size > 0:
                # IoU 条件保护版本：
                # 若 causal top-k 已经覆盖了 semantic top anchors，则不额外保护；
                # 若二者重合度低，说明 causal 可能漏掉语言目标，于是触发语义保护。
                causal_ref = set(int(x) for x in _top_local(causal[idx], k).tolist())
                sem_ref = set(int(x) for x in loc.tolist())
                union = len(causal_ref | sem_ref)
                iou = len(causal_ref & sem_ref) / max(1, union)
                # Protect semantic anchors only when the causal set does not
                # already cover them. This mimics an alignment-threshold rule:
                # high overlap -> trust causal ranking; low overlap -> reserve
                # a small semantic budget.
                if iou < float(semantic_iou_threshold):
                    selected.update(sem_ref)
                    bonus[loc] += float(semantic_bonus)
                    counts["semantic"] += int(loc.size)
            else:
                selected.update(int(x) for x in loc.tolist())
                bonus[loc] += float(semantic_bonus)
                counts["semantic"] += int(loc.size)
        if mot is not None and motion_ratio > 0:
            # motion anchor 保护动态区域，适合物体被推动/夹爪接近/场景变化明显的阶段。
            kk = int(round(k * float(motion_ratio)))
            loc = _top_local(mot[idx], kk)
            selected.update(int(x) for x in loc.tolist())
            bonus[loc] += float(motion_bonus)
            counts["motion"] += int(loc.size)
        if geo is not None and geometric_ratio > 0:
            # geometric anchor 保护边缘和接触结构，避免高剪枝率下只保留纹理平坦区域。
            kk = int(round(k * float(geometric_ratio)))
            loc = _top_local(geo[idx], kk)
            selected.update(int(x) for x in loc.tolist())
            bonus[loc] += float(geometric_bonus)
            counts["geometric"] += int(loc.size)

        rank_scores = causal[idx] + bonus
        if len(selected) < k:
            # anchor 不足 K 时，回到 causal+bonus 排名补齐。
            for j in np.argsort(-rank_scores):
                selected.add(int(j))
                if len(selected) >= k:
                    break
        chosen = np.fromiter(selected, dtype=np.int64)
        if chosen.size > k:
            # anchor union 超预算时，仍按 causal+bonus 选回 K 个，确保固定预算。
            chosen_scores = rank_scores[chosen]
            chosen = chosen[np.argpartition(-chosen_scores, k - 1)[:k]]
        mask[idx[chosen]] = True

    return mask, counts


def causal_anchor_boosted_scores(
    causal_scores: np.ndarray,
    keep_ratio: float,
    cam_ids: np.ndarray | None,
    *,
    semantic_scores: np.ndarray | None = None,
    motion_scores: np.ndarray | None = None,
    geometric_scores: np.ndarray | None = None,
    semantic_ratio: float = 0.0,
    motion_ratio: float = 0.0,
    geometric_ratio: float = 0.0,
    semantic_bonus: float = 0.03,
    motion_bonus: float = 0.03,
    geometric_bonus: float = 0.02,
    semantic_iou_threshold: float = -1.0,
    per_camera: bool = True,
) -> tuple[np.ndarray, dict[str, int]]:
    """Return causal scores plus anchor bonuses, without selecting a mask.

    中文说明：
    这个函数用于组合版 selector，例如：

        Gate + SemanticIoUProtect + SpatialNMS

    纯 `causal_anchor_mask` 会直接输出最终 mask，因此如果同时打开
    spatial_nms，它会绕过 redundancy selector。这里改成只给 semantic /
    motion / geometry anchor 对应 token 加一个小 bonus，然后把加权后的
    分数继续交给 complementary selector 做 spatial_nms / density / MMR。

    这样组合逻辑就是：

    1. Gate causal score 仍然是主体。
    2. Semantic IoU 低时，对语义目标 token 加保护 bonus。
    3. SpatialNMS 在 boosted score 上做固定预算去冗余。
    4. 最终保留 token 数仍然由后续 selector 严格控制。
    """
    causal = np.nan_to_num(np.asarray(causal_scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    n = int(causal.size)
    sem = None if semantic_scores is None else _normalize01(np.asarray(semantic_scores, dtype=np.float32).reshape(-1)[:n])
    mot = None if motion_scores is None else _normalize01(np.asarray(motion_scores, dtype=np.float32).reshape(-1)[:n])
    geo = None if geometric_scores is None else _normalize01(np.asarray(geometric_scores, dtype=np.float32).reshape(-1)[:n])

    if cam_ids is None or not per_camera:
        groups = [np.arange(n, dtype=np.int64)]
    else:
        cam_ids = np.asarray(cam_ids).reshape(-1)
        groups = [np.where(cam_ids == cam)[0] for cam in sorted(set(cam_ids.tolist()))]

    boosted = causal.copy()
    counts = {"semantic": 0, "motion": 0, "geometric": 0}
    for idx in groups:
        if idx.size == 0:
            continue
        k = max(1, min(idx.size, int(round(idx.size * float(keep_ratio)))))
        local_bonus = np.zeros(idx.size, dtype=np.float32)

        if sem is not None and semantic_ratio > 0:
            kk = int(round(k * float(semantic_ratio)))
            loc = _top_local(sem[idx], kk)
            if float(semantic_iou_threshold) >= 0.0 and loc.size > 0:
                causal_ref = set(int(x) for x in _top_local(causal[idx], k).tolist())
                sem_ref = set(int(x) for x in loc.tolist())
                union = len(causal_ref | sem_ref)
                iou = len(causal_ref & sem_ref) / max(1, union)
                # IoU 足够高说明 Gate 已经覆盖语义区域，不需要额外加分；
                # IoU 低则说明语义目标可能被 Gate 漏掉，触发轻量保护。
                if iou < float(semantic_iou_threshold):
                    local_bonus[loc] += float(semantic_bonus)
                    counts["semantic"] += int(loc.size)
            else:
                local_bonus[loc] += float(semantic_bonus)
                counts["semantic"] += int(loc.size)

        if mot is not None and motion_ratio > 0:
            kk = int(round(k * float(motion_ratio)))
            loc = _top_local(mot[idx], kk)
            local_bonus[loc] += float(motion_bonus)
            counts["motion"] += int(loc.size)

        if geo is not None and geometric_ratio > 0:
            kk = int(round(k * float(geometric_ratio)))
            loc = _top_local(geo[idx], kk)
            local_bonus[loc] += float(geometric_bonus)
            counts["geometric"] += int(loc.size)

        boosted[idx] = causal[idx] + local_bonus

    return boosted.astype(np.float32), counts
