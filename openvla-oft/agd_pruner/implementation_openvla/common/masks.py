from __future__ import annotations

import numpy as np


def make_cam_ids(n_vis: int, num_cams: int = 2) -> np.ndarray:
    # OpenVLA-OFT 的多视角视觉 token 在序列里通常是按视角连续排列的。
    # 这个函数给每个 token 标注 camera id，后续 per-camera top-k、
    # view floor、可视化统计都会用到。
    per = int(n_vis) // int(num_cams)
    cam_ids = np.repeat(np.arange(num_cams, dtype=np.int64), per)
    if cam_ids.size < n_vis:
        cam_ids = np.pad(cam_ids, (0, n_vis - cam_ids.size), constant_values=num_cams - 1)
    return cam_ids


def grid_shape(n: int) -> tuple[int, int]:
    # 将一维 token 序列近似还原成二维 patch 网格，用于 LocalMean、
    # LocalExpansion、Spatial NMS 和可视化 overlay。
    h = int(round(np.sqrt(max(1, n))))
    w = int(np.ceil(n / max(1, h)))
    if h * w < n:
        h += 1
    return h, w


def topk_mask(scores: np.ndarray, keep_ratio: float, cam_ids: np.ndarray | None = None, per_camera: bool = True):
    # 最基础的 Gate top-k：
    # - per_camera=True 时，每个视角固定保留相同比例 token，是我们最初的安全策略。
    # - per_camera=False 时，全局共享一个预算，两个视角按分数竞争。
    # 返回 bool mask，True 表示保留，False 表示删除。
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    keep_ratio = float(keep_ratio)
    if keep_ratio >= 1.0:
        return np.ones(scores.shape[0], dtype=bool)
    if cam_ids is None or not per_camera:
        k = max(1, min(scores.size, int(round(scores.size * keep_ratio))))
        idx = np.argpartition(-scores, k - 1)[:k]
        mask = np.zeros(scores.size, dtype=bool)
        mask[idx] = True
        return mask
    cam_ids = np.asarray(cam_ids).reshape(-1)
    mask = np.zeros(scores.size, dtype=bool)
    for cam in sorted(set(cam_ids.tolist())):
        idx = np.where(cam_ids == cam)[0]
        if idx.size == 0:
            continue
        k = max(1, min(idx.size, int(round(idx.size * keep_ratio))))
        keep = idx[np.argpartition(-scores[idx], k - 1)[:k]]
        mask[keep] = True
    return mask


def _positive_mass(scores: np.ndarray, mode: str = "shift", temperature: float = 1.0, eps: float = 1e-8) -> np.ndarray:
    """Convert arbitrary Gate logits into non-negative sensitivity evidence mass.

    Gate training optimizes ranking, so its absolute logit scale is not a
    calibrated probability.  For mass-threshold budgeting we only need a
    monotonic positive evidence curve.  ``shift`` preserves the within-view
    score shape after subtracting the minimum; ``softmax`` is available for a
    sharper distribution diagnostic.
    """
    x = np.nan_to_num(np.asarray(scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    mode = str(mode).lower()
    if x.size == 0:
        return x
    if mode == "softmax":
        tau = max(float(temperature), 1e-6)
        z = (x - float(x.max())) / tau
        z = np.exp(np.clip(z, -60.0, 20.0)).astype(np.float32)
        total = float(z.sum())
        return z / total if total > eps else np.ones_like(z, dtype=np.float32) / max(1, z.size)
    if mode == "relu":
        y = np.maximum(x, 0.0).astype(np.float32)
    else:
        y = (x - float(x.min())).astype(np.float32)
    total = float(y.sum())
    if total <= eps:
        return np.ones_like(y, dtype=np.float32)
    return y + float(eps)


def causal_mass_adaptive_mask(
    scores: np.ndarray,
    tau: float,
    cam_ids: np.ndarray | None,
    *,
    mode: str = "bucket",
    bucket_keep_ratios: tuple[float, ...] | list[float] | np.ndarray = (0.05, 0.10, 0.15, 0.20),
    mass_mode: str = "shift",
    mass_temperature: float = 1.0,
    min_tokens_per_view: int = 1,
) -> tuple[np.ndarray, dict]:
    """Per-view causal-mass adaptive visual-token selection.

    For each camera independently, sort tokens by Gate score and keep the
    minimum number whose positive sensitivity mass reaches ``tau``.  This is
    the training-free adaptive-budget rule: easy/redundant frames keep fewer
    tokens, while frames with spread-out sensitivity evidence keep more.

    ``mode='continuous'`` returns the exact per-view mass budget.  ``mode=
    'bucket'`` maps each per-view budget upward to a fixed set of token-ratio
    buckets, reducing the number of sequence shapes used by later inference.
    """
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    n = int(scores.size)
    if n == 0:
        return np.zeros(0, dtype=bool), {"mode": "causal_mass_adaptive", "kept_tokens": 0}
    tau = float(np.clip(tau, 0.0, 1.0))
    if cam_ids is None:
        cam_ids = np.zeros(n, dtype=np.int64)
    cam_ids = np.asarray(cam_ids).reshape(-1)
    cams = sorted(set(cam_ids.tolist()))
    if not cams:
        cams = [0]
        cam_ids = np.zeros(n, dtype=np.int64)

    buckets = np.asarray(list(bucket_keep_ratios), dtype=np.float32)
    buckets = np.asarray([b for b in buckets if b > 0.0], dtype=np.float32)
    if buckets.size == 0:
        buckets = np.asarray([0.05, 0.10, 0.15, 0.20], dtype=np.float32)
    buckets = np.unique(np.clip(buckets, 1e-6, 1.0))

    mask = np.zeros(n, dtype=bool)
    per_view: dict[str, dict] = {}
    for cam in cams:
        idx = np.where(cam_ids == cam)[0]
        if idx.size == 0:
            continue
        local_scores = scores[idx]
        mass = _positive_mass(local_scores, mode=mass_mode, temperature=mass_temperature)
        order = np.argsort(-local_scores)
        ordered_mass = mass[order]
        denom = max(float(ordered_mass.sum()), 1e-8)
        cdf = np.cumsum(ordered_mass) / denom
        raw_k = int(np.searchsorted(cdf, tau, side="left") + 1)
        raw_k = max(int(min_tokens_per_view), min(int(idx.size), raw_k))
        raw_ratio = float(raw_k / max(1, int(idx.size)))
        if str(mode).lower() == "bucket":
            candidates = buckets[buckets >= raw_ratio - 1e-9]
            bucket_ratio = float(candidates[0]) if candidates.size else float(buckets[-1])
            k = max(raw_k, int(np.ceil(idx.size * bucket_ratio)))
            k = max(int(min_tokens_per_view), min(int(idx.size), int(k)))
        else:
            bucket_ratio = raw_ratio
            k = raw_k
        keep_local = idx[order[:k]]
        mask[keep_local] = True
        per_view[str(int(cam))] = {
            "num_tokens": int(idx.size),
            "raw_k": int(raw_k),
            "kept": int(k),
            "raw_keep_ratio": float(raw_ratio),
            "bucket_keep_ratio": float(bucket_ratio),
            "covered_mass": float(cdf[min(k, cdf.size) - 1]) if cdf.size else 0.0,
        }
    info = {
        "mode": "causal_mass_adaptive",
        "tau": float(tau),
        "budget_mode": str(mode),
        "mass_mode": str(mass_mode),
        "bucket_keep_ratios": [float(x) for x in buckets.tolist()],
        "kept_tokens": int(mask.sum()),
        "actual_keep_ratio": float(mask.mean()),
        "per_view": per_view,
    }
    return mask, info


def target_keep_count(n: int, keep_ratio: float, cam_ids: np.ndarray | None = None) -> int:
    """Return the kept-token budget used for fair pruning comparisons.

    When camera ids are available, match the existing fixed per-camera budget
    exactly by summing each camera's rounded quota.  This preserves the current
    OpenVLA-OFT token counts at prune10/30/50/70: 460/358/256/154 for two
    256-token views, instead of global rounding to 461 at keep=90%.
    """
    # 固定预算实验的核心工具：
    # 所有改进 selector 都必须和这个函数得到的 K 对齐，
    # 否则成功率/延迟/FLOPs 的比较就不公平。
    keep_ratio = float(keep_ratio)
    n = int(n)
    if n <= 0:
        return 0
    if keep_ratio >= 1.0:
        return n
    if cam_ids is None:
        return max(1, min(n, int(round(n * keep_ratio))))
    cam_ids = np.asarray(cam_ids).reshape(-1)
    total = 0
    for cam in sorted(set(cam_ids.tolist())):
        idx = np.where(cam_ids == cam)[0]
        if idx.size:
            total += max(1, min(idx.size, int(round(idx.size * keep_ratio))))
    return max(1, min(n, int(total)))


def _topk_exact(scores: np.ndarray, k: int) -> np.ndarray:
    # 给定明确 K 的 top-k，主要供 global_topk/view_adaptive 等固定预算策略使用。
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    k = max(0, min(scores.size, int(k)))
    if k <= 0:
        return np.zeros(scores.size, dtype=bool)
    if k >= scores.size:
        return np.ones(scores.size, dtype=bool)
    idx = np.argpartition(-scores, k - 1)[:k]
    mask = np.zeros(scores.size, dtype=bool)
    mask[idx] = True
    return mask


def global_topk_mask(scores: np.ndarray, keep_ratio: float, cam_ids: np.ndarray | None = None) -> np.ndarray:
    """Select top-k tokens across all camera views with one shared budget."""
    # 双视角全局 top-k：不再每个视角固定比例，而是所有 token 一起竞争。
    # 这可以检查“固定每个 camera 一样多”是否限制了 Gate 的表达能力。
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    return _topk_exact(scores, target_keep_count(scores.size, keep_ratio, cam_ids))


def view_adaptive_mask(
    scores: np.ndarray,
    keep_ratio: float,
    cam_ids: np.ndarray | None,
    *,
    min_budget_share: float = 0.35,
    max_budget_share: float = 0.65,
) -> np.ndarray:
    """View-adaptive causal top-k with per-camera safety bounds.

    The total number of kept visual tokens is identical to global top-k:
    ``round(N * keep_ratio)``.  Unlike fixed per-camera top-k, the remaining
    budget after the safety floor is globally assigned by causal score.  Unlike
    pure global top-k, each camera view is protected by a minimum share and an
    optional maximum share of the total kept-token budget.

    For two views, the default [0.35, 0.65] means each view keeps at least 35%
    and at most 65% of the final kept-token budget.  This is deliberately more
    conservative than a raw 15% per-view token floor at high pruning rates.
    """
    # V1.4-B 视角自适应预算：
    # 总 token 数仍固定，但每个视角的保留数可以随当前 causal score 分布变化。
    # 与纯 global top-k 相比，它加入了 min/max share，避免某个视角被删得过狠。
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    keep_ratio = float(keep_ratio)
    n = int(scores.size)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if keep_ratio >= 1.0:
        return np.ones(n, dtype=bool)
    if cam_ids is None:
        return global_topk_mask(scores, keep_ratio)

    cam_ids = np.asarray(cam_ids).reshape(-1)
    cams = sorted(set(cam_ids.tolist()))
    if len(cams) <= 1:
        return global_topk_mask(scores, keep_ratio)

    total_k = target_keep_count(n, keep_ratio, cam_ids)
    min_budget_share = float(np.clip(min_budget_share, 0.0, 1.0))
    max_budget_share = float(np.clip(max_budget_share, min_budget_share, 1.0))

    groups = {cam: np.where(cam_ids == cam)[0] for cam in cams}
    # floors 是每个视角最少保留的 token 数。
    # 先满足 floor，再把剩余预算交给全局高 causal score token 竞争。
    floors = {cam: min(groups[cam].size, int(np.floor(total_k * min_budget_share))) for cam in cams}
    floor_sum = int(sum(floors.values()))
    if floor_sum > total_k:
        # Too-conservative settings can make the requested floors impossible.
        # Fall back to an equal safe split and distribute any remainder by score.
        base = total_k // len(cams)
        rem = total_k - base * len(cams)
        floors = {}
        cam_order = sorted(cams, key=lambda c: float(np.max(scores[groups[c]])) if groups[c].size else -np.inf, reverse=True)
        for cam in cams:
            floors[cam] = min(groups[cam].size, base)
        for cam in cam_order[:rem]:
            if floors[cam] < groups[cam].size:
                floors[cam] += 1

    caps = {cam: min(groups[cam].size, max(1, int(np.ceil(total_k * max_budget_share)))) for cam in cams}
    # Ensure the cap never drops below the safety floor.
    for cam in cams:
        caps[cam] = max(caps[cam], floors[cam])
    if sum(caps.values()) < total_k:
        # If max share is too strict for the number of views, relax it rather
        # than silently returning fewer kept tokens.
        caps = {cam: groups[cam].size for cam in cams}

    mask = np.zeros(n, dtype=bool)
    counts = {cam: 0 for cam in cams}
    selected: set[int] = set()

    for cam in cams:
        # 先在每个视角内部选 floor 个最高分 token，建立安全底线。
        idx = groups[cam]
        k = min(floors[cam], idx.size)
        if k <= 0:
            continue
        local = idx[np.argpartition(-scores[idx], k - 1)[:k]]
        for token_idx in local.tolist():
            selected.add(int(token_idx))
        counts[cam] = len(local)

    remaining = total_k - len(selected)
    if remaining > 0:
        # 剩余预算全局按 causal score 分配，但不能超过每个视角的 cap。
        order = np.argsort(-scores)
        for token_idx in order.tolist():
            if token_idx in selected:
                continue
            cam = int(cam_ids[token_idx])
            if counts.get(cam, 0) >= caps.get(cam, 0):
                continue
            selected.add(int(token_idx))
            counts[cam] = counts.get(cam, 0) + 1
            remaining -= 1
            if remaining <= 0:
                break

    if len(selected) < total_k:
        # Last-resort fill in case all caps were exhausted due to uneven camera
        # sizes. This preserves exact budget while still honoring floors first.
        for token_idx in np.argsort(-scores).tolist():
            if token_idx not in selected:
                selected.add(int(token_idx))
                if len(selected) >= total_k:
                    break

    chosen = np.fromiter(selected, dtype=np.int64)
    if chosen.size > total_k:
        chosen_scores = scores[chosen]
        chosen = chosen[np.argpartition(-chosen_scores, total_k - 1)[:total_k]]
    mask[chosen] = True
    return mask


def _normalize01_np(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if values.size == 0:
        return values
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - lo) / (hi - lo)).astype(np.float32)


def per_view_adaptive_mask(
    scores: np.ndarray,
    keep_ratio: float,
    cam_ids: np.ndarray | None,
    *,
    min_budget_share: float = 0.40,
    max_budget_share: float = 0.60,
) -> np.ndarray:
    """Per-view-first adaptive top-k with mild cross-view budget adjustment.

    This is a conservative middle ground between fixed per-camera top-k and
    raw global score-mass allocation.  It first treats each view independently,
    so score-scale mismatch across cameras cannot dominate the initial ranking.
    Then it lets a small amount of budget move across views according to the
    per-view-normalized top-token mass.  The final token count is identical to
    the original per-camera pruning budget.
    """
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    keep_ratio = float(keep_ratio)
    n = int(scores.size)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if keep_ratio >= 1.0:
        return np.ones(n, dtype=bool)
    if cam_ids is None:
        return global_topk_mask(scores, keep_ratio)

    cam_ids = np.asarray(cam_ids).reshape(-1)
    cams = sorted(set(cam_ids.tolist()))
    if len(cams) <= 1:
        return global_topk_mask(scores, keep_ratio)

    groups = {cam: np.where(cam_ids == cam)[0] for cam in cams}
    total_k = target_keep_count(n, keep_ratio, cam_ids)
    base = {cam: max(1, min(groups[cam].size, int(round(groups[cam].size * keep_ratio)))) for cam in cams}
    min_budget_share = float(np.clip(min_budget_share, 0.0, 1.0))
    max_budget_share = float(np.clip(max_budget_share, min_budget_share, 1.0))
    floors = {cam: min(groups[cam].size, int(np.floor(total_k * min_budget_share))) for cam in cams}
    caps = {cam: min(groups[cam].size, max(floors[cam], int(np.ceil(total_k * max_budget_share)))) for cam in cams}

    if sum(floors.values()) > total_k:
        per = total_k // len(cams)
        rem = total_k - per * len(cams)
        floors = {cam: min(groups[cam].size, per) for cam in cams}
        order = sorted(cams, key=lambda c: float(scores[groups[c]].max()) if groups[c].size else -np.inf, reverse=True)
        for cam in order[:rem]:
            if floors[cam] < groups[cam].size:
                floors[cam] += 1
        caps = {cam: groups[cam].size for cam in cams}
    if sum(caps.values()) < total_k:
        caps = {cam: groups[cam].size for cam in cams}

    # Local normalization is the important part: a view with a different score
    # scale should not lose its best local evidence before we even compare
    # views.  Use only the top local base budget to estimate view usefulness;
    # summing every normalized token would mostly measure view size.
    masses = {}
    for cam in cams:
        idx = groups[cam]
        local_norm = _normalize01_np(scores[idx])
        k0 = max(1, min(int(base[cam]), int(idx.size)))
        local_keep = np.argpartition(-local_norm, k0 - 1)[:k0]
        masses[cam] = float(local_norm[local_keep].sum()) + 1e-6
    mass_total = float(sum(masses.values()))
    if mass_total <= 1e-8:
        masses = {cam: 1.0 for cam in cams}
        mass_total = float(len(cams))

    raw = {cam: total_k * masses[cam] / mass_total for cam in cams}
    budgets = {cam: max(floors[cam], min(caps[cam], int(np.floor(raw[cam])))) for cam in cams}
    while int(sum(budgets.values())) > total_k:
        candidates = [cam for cam in cams if budgets[cam] > floors[cam]]
        if not candidates:
            break
        cam = max(candidates, key=lambda c: budgets[c] - raw[c])
        budgets[cam] -= 1
    while int(sum(budgets.values())) < total_k:
        candidates = [cam for cam in cams if budgets[cam] < caps[cam]]
        if not candidates:
            break
        cam = max(candidates, key=lambda c: raw[c] - budgets[c])
        budgets[cam] += 1

    mask = np.zeros(n, dtype=bool)
    for cam in cams:
        idx = groups[cam]
        k = max(0, min(int(budgets[cam]), int(idx.size)))
        if k <= 0:
            continue
        keep = idx[np.argpartition(-scores[idx], k - 1)[:k]]
        mask[keep] = True
    if int(mask.sum()) != int(total_k):
        fill_scores = scores.copy()
        fill_scores[mask] += 10.0
        fixed = np.argpartition(-fill_scores, total_k - 1)[:total_k]
        mask = np.zeros(n, dtype=bool)
        mask[fixed] = True
    return mask


def _local_mean_2d(values: np.ndarray, window: int = 3) -> np.ndarray:
    # 在二维 token 网格上做局部均值。
    # 目的不是模糊掉 Gate，而是给孤立高分/低分 token 一个邻域上下文。
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    n = int(values.size)
    if n <= 1 or window <= 1:
        return values.copy()
    gh, gw = grid_shape(n)
    grid = np.full((gh, gw), np.nan, dtype=np.float32)
    grid.reshape(-1)[:n] = values
    radius = max(1, int(window) // 2)
    out = np.zeros(n, dtype=np.float32)
    for idx in range(n):
        y, x = divmod(idx, gw)
        y0, y1 = max(0, y - radius), min(gh, y + radius + 1)
        x0, x1 = max(0, x - radius), min(gw, x + radius + 1)
        patch = grid[y0:y1, x0:x1]
        valid = patch[np.isfinite(patch)]
        out[idx] = float(valid.mean()) if valid.size else float(values[idx])
    return out


def local_mean_scores(
    scores: np.ndarray,
    cam_ids: np.ndarray | None = None,
    *,
    alpha: float = 0.8,
    local_window: int = 3,
    per_camera: bool = True,
) -> np.ndarray:
    """Blend raw token scores with a per-camera local mean prior.

    The raw causal score remains the dominant signal. The local term only nudges
    isolated high/low points toward their spatial neighborhood.
    """
    # V1.1 的第一步：LocalMean score smoothing。
    # alpha 越接近 1，越相信原始 causal Gate；
    # alpha 越小，越强调邻域平均，空间连贯性更强但可能损失尖锐关键点。
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    if scores.size <= 1 or local_window <= 1:
        return scores.copy()
    out = np.zeros_like(scores)
    if cam_ids is None or not per_camera:
        local = _local_mean_2d(scores, window=local_window)
        return alpha * scores + (1.0 - alpha) * local
    cam_ids = np.asarray(cam_ids).reshape(-1)
    for cam in sorted(set(cam_ids.tolist())):
        idx = np.where(cam_ids == cam)[0]
        if idx.size == 0:
            continue
        local = _local_mean_2d(scores[idx], window=local_window)
        out[idx] = alpha * scores[idx] + (1.0 - alpha) * local
    return out


def _neighbor_indices(seed_local: np.ndarray, n: int, window: int = 3) -> np.ndarray:
    # 给一组 seed token 找二维网格邻域。
    # LocalExpansion 用它把预算从孤立 seed 扩展到 seed 周围的局部区域。
    if seed_local.size == 0:
        return seed_local.astype(np.int64)
    gh, gw = grid_shape(n)
    radius = max(1, int(window) // 2)
    selected = set(int(i) for i in seed_local.tolist())
    for idx in seed_local.tolist():
        y, x = divmod(int(idx), gw)
        for yy in range(max(0, y - radius), min(gh, y + radius + 1)):
            for xx in range(max(0, x - radius), min(gw, x + radius + 1)):
                j = yy * gw + xx
                if j < n:
                    selected.add(j)
    return np.fromiter(selected, dtype=np.int64)


def spatial_coherent_mask(
    scores: np.ndarray,
    keep_ratio: float,
    cam_ids: np.ndarray | None = None,
    *,
    per_camera: bool = True,
    alpha: float = 0.8,
    local_window: int = 3,
    seed_ratio: float = 0.7,
    local_expansion: bool = True,
) -> np.ndarray:
    """V1.1 Gate selection: LocalMean smoothing plus seed-neighborhood fill.

    This keeps the original per-camera keep budget exactly. First we smooth the
    Gate score with a local spatial prior, then select high-score seeds and
    reserve part of the budget for their neighbors. Remaining budget is filled
    by the smoothed ranking.
    """
    # V1.1 Spatial-Coherent Causal Selection：
    # 1. 对 Gate 分数做 LocalMean，减少孤立噪声。
    # 2. 先选一批高分 seeds。
    # 3. 把 seeds 的邻域加入候选，鼓励保留成片区域。
    # 4. 若候选不足 K，则按平滑后的 Gate 分数补齐；若超 K，则按分数截断。
    #
    # 关键点：最终 K 与原始 top-k 完全一致，不改变剪枝率。
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    keep_ratio = float(keep_ratio)
    if keep_ratio >= 1.0:
        return np.ones(scores.shape[0], dtype=bool)
    smooth = local_mean_scores(scores, cam_ids, alpha=alpha, local_window=local_window, per_camera=per_camera)
    if not local_expansion:
        return topk_mask(smooth, keep_ratio, cam_ids=cam_ids, per_camera=per_camera)

    if cam_ids is None or not per_camera:
        groups = [(np.arange(scores.size, dtype=np.int64),)]
    else:
        cam_ids = np.asarray(cam_ids).reshape(-1)
        groups = [(np.where(cam_ids == cam)[0],) for cam in sorted(set(cam_ids.tolist()))]

    mask = np.zeros(scores.size, dtype=bool)
    seed_ratio = float(np.clip(seed_ratio, 0.05, 1.0))
    for (idx,) in groups:
        if idx.size == 0:
            continue
        # 每个 camera 内独立计算 K，保持与原始 per-camera Gate top-k 同预算。
        k = max(1, min(idx.size, int(round(idx.size * keep_ratio))))

        # seed_ratio 控制预算中多少比例先给 causal 高分 seed。
        # 剩余预算通过邻域扩展和 ranking fill 分配。
        n_seed = max(1, min(k, int(round(k * seed_ratio))))
        local_scores = smooth[idx]
        seed_local = np.argpartition(-local_scores, n_seed - 1)[:n_seed]
        candidate_local = _neighbor_indices(seed_local, idx.size, window=local_window)
        if candidate_local.size >= k:
            # seed 邻域候选已经足够时，在候选内按平滑分数取 top-k。
            candidate_scores = local_scores[candidate_local]
            chosen_local = candidate_local[np.argpartition(-candidate_scores, k - 1)[:k]]
        else:
            # 邻域候选不足时，保留已有邻域，再用全局局部 scores 补齐。
            chosen = set(int(j) for j in candidate_local.tolist())
            need = k - len(chosen)
            order = np.argsort(-local_scores)
            for j in order:
                if int(j) not in chosen:
                    chosen.add(int(j))
                    need -= 1
                    if need <= 0:
                        break
            chosen_local = np.fromiter(chosen, dtype=np.int64)
        mask[idx[chosen_local[:k]]] = True
    return mask


class TemporalMaskState:
    """Small state holder for V1.2 temporal EMA / persistence selection."""

    def __init__(self):
        # ema_scores 保存上一帧累积后的分数。
        self.ema_scores: np.ndarray | None = None
        # prev_mask 保存上一帧最终保留集合，用于 persistence。
        self.prev_mask: np.ndarray | None = None

    def reset(self):
        # 新 episode 或 token 数变化时清空状态，避免跨轨迹污染。
        self.ema_scores = None
        self.prev_mask = None


def temporal_spatial_mask(
    scores: np.ndarray,
    keep_ratio: float,
    cam_ids: np.ndarray | None = None,
    *,
    state: TemporalMaskState | None = None,
    reset: bool = False,
    per_camera: bool = True,
    alpha: float = 0.8,
    local_window: int = 3,
    seed_ratio: float = 0.7,
    ema_beta: float = 0.7,
    persist_ratio: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, float]:
    """V1.2 selection: V1.1 spatial coherence plus temporal EMA/persistence.

    Returns `(mask, temporal_scores, temporal_iou_with_prev)`.
    The keep budget remains exactly the same as regular per-camera top-k.
    """
    # V1.2 = V1.1 空间连贯 + Temporal EMA/Persistence。
    #
    # EMA 部分：
    # temporal_scores_t = beta * temporal_scores_{t-1} + (1-beta) * spatial_scores_t
    # 让短时间内的选择不要被单帧噪声强烈影响。
    #
    # Persistence 部分：
    # 从上一帧 mask 中保留一小部分仍然高分的 token，再用当前分数补齐 K。
    # 这降低相邻帧 mask 抖动，但不会改变总预算。
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if state is None:
        state = TemporalMaskState()
    if reset or state.ema_scores is None or state.ema_scores.shape != scores.shape:
        state.reset()

    spatial_scores = local_mean_scores(scores, cam_ids, alpha=alpha, local_window=local_window, per_camera=per_camera)
    beta = float(np.clip(ema_beta, 0.0, 0.98))
    if state.ema_scores is None:
        # 第一帧没有历史，直接使用当前空间平滑分数。
        temporal_scores = spatial_scores.copy()
    else:
        # 后续帧使用 EMA 平滑，beta 越大越稳定，越小越跟随当前帧。
        temporal_scores = beta * state.ema_scores + (1.0 - beta) * spatial_scores

    base_mask = spatial_coherent_mask(
        temporal_scores,
        keep_ratio,
        cam_ids,
        per_camera=per_camera,
        alpha=1.0,
        local_window=local_window,
        seed_ratio=seed_ratio,
        local_expansion=True,
    )
    prev = state.prev_mask
    temporal_iou = -1.0
    final_mask = base_mask
    persist_ratio = float(np.clip(persist_ratio, 0.0, 0.5))
    if prev is not None and prev.shape == base_mask.shape and persist_ratio > 0.0 and keep_ratio < 1.0:
        if cam_ids is None or not per_camera:
            groups = [np.arange(scores.size, dtype=np.int64)]
        else:
            cam_ids = np.asarray(cam_ids).reshape(-1)
            groups = [np.where(cam_ids == cam)[0] for cam in sorted(set(cam_ids.tolist()))]
        final_mask = np.zeros_like(base_mask)
        for idx in groups:
            if idx.size == 0:
                continue
            k = max(1, min(idx.size, int(round(idx.size * keep_ratio))))
            k_persist = min(k, int(round(k * persist_ratio)))
            selected: set[int] = set()
            if k_persist > 0:
                # 在上一帧保留的 token 中，挑当前 temporal_scores 仍然高的一小部分继续保留。
                # 这样保留的是“仍然重要的历史 token”，不是无条件沿用旧 mask。
                prev_local = np.where(prev[idx])[0]
                if prev_local.size:
                    prev_scores = temporal_scores[idx][prev_local]
                    keep_prev = prev_local[np.argpartition(-prev_scores, min(k_persist, prev_local.size) - 1)[: min(k_persist, prev_local.size)]]
                    selected.update(int(x) for x in keep_prev.tolist())
            order = np.argsort(-temporal_scores[idx])
            # 用当前 temporal_scores 补齐剩余预算，保证总数仍然是 K。
            for j in order:
                selected.add(int(j))
                if len(selected) >= k:
                    break
            chosen = np.fromiter(selected, dtype=np.int64)
            # If persistence plus ranking overfilled due to ties/rounding, keep best.
            if chosen.size > k:
                chosen_scores = temporal_scores[idx][chosen]
                chosen = chosen[np.argpartition(-chosen_scores, k - 1)[:k]]
            final_mask[idx[chosen]] = True

        union = np.logical_or(prev, final_mask).sum()
        # temporal_iou 用来量化相邻帧 mask 稳定性，越高说明抖动越小。
        temporal_iou = float(np.logical_and(prev, final_mask).sum() / max(1, union))

    state.ema_scores = temporal_scores.copy()
    state.prev_mask = final_mask.copy()
    return final_mask, temporal_scores, temporal_iou


def temporal_only_mask(
    scores: np.ndarray,
    keep_ratio: float,
    cam_ids: np.ndarray | None = None,
    *,
    state: TemporalMaskState | None = None,
    reset: bool = False,
    per_camera: bool = True,
    ema_beta: float = 0.7,
    persist_ratio: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Temporal-only selection: raw Gate scores plus EMA/persistence.

    This is the clean ablation for the temporal prior. It intentionally avoids
    LocalMean and LocalExpansion, so any difference from plain Gate comes only
    from score smoothing over time and a small previous-mask persistence term.
    The per-camera keep budget is kept exactly unchanged.
    """
    # Temporal-only 是 V1.2 的干净消融：
    # 只测试 EMA/Persistence 本身，不加 LocalMean/LocalExpansion。
    # 因此它和 plain Gate 的差异可以归因于“时序稳定性”。
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if state is None:
        state = TemporalMaskState()
    if reset or state.ema_scores is None or state.ema_scores.shape != scores.shape:
        state.reset()

    beta = float(np.clip(ema_beta, 0.0, 0.98))
    if state.ema_scores is None:
        # 第一帧直接使用原始 Gate 分数。
        temporal_scores = scores.copy()
    else:
        # 后续帧用 EMA 平滑原始 Gate 分数。
        temporal_scores = beta * state.ema_scores + (1.0 - beta) * scores

    base_mask = topk_mask(temporal_scores, keep_ratio, cam_ids=cam_ids, per_camera=per_camera)
    prev = state.prev_mask
    temporal_iou = -1.0
    final_mask = base_mask

    persist_ratio = float(np.clip(persist_ratio, 0.0, 0.5))
    if prev is not None and prev.shape == base_mask.shape and persist_ratio > 0.0 and keep_ratio < 1.0:
        if cam_ids is None or not per_camera:
            groups = [np.arange(scores.size, dtype=np.int64)]
        else:
            cam_ids = np.asarray(cam_ids).reshape(-1)
            groups = [np.where(cam_ids == cam)[0] for cam in sorted(set(cam_ids.tolist()))]

        final_mask = np.zeros_like(base_mask)
        for idx in groups:
            if idx.size == 0:
                continue
            k = max(1, min(idx.size, int(round(idx.size * keep_ratio))))
            k_persist = min(k, int(round(k * persist_ratio)))
            selected: set[int] = set()
            if k_persist > 0:
                # 从上一帧 mask 中继承少量当前仍高分 token，降低 mask 闪烁。
                prev_local = np.where(prev[idx])[0]
                if prev_local.size:
                    prev_scores = temporal_scores[idx][prev_local]
                    n_prev = min(k_persist, prev_local.size)
                    keep_prev = prev_local[np.argpartition(-prev_scores, n_prev - 1)[:n_prev]]
                    selected.update(int(x) for x in keep_prev.tolist())
            order = np.argsort(-temporal_scores[idx])
            for j in order:
                selected.add(int(j))
                if len(selected) >= k:
                    break
            chosen = np.fromiter(selected, dtype=np.int64)
            if chosen.size > k:
                chosen_scores = temporal_scores[idx][chosen]
                chosen = chosen[np.argpartition(-chosen_scores, k - 1)[:k]]
            final_mask[idx[chosen]] = True

        union = np.logical_or(prev, final_mask).sum()
        temporal_iou = float(np.logical_and(prev, final_mask).sum() / max(1, union))

    state.ema_scores = temporal_scores.copy()
    state.prev_mask = final_mask.copy()
    return final_mask, temporal_scores, temporal_iou


def random_mask(n_vis: int, keep_ratio: float, cam_ids: np.ndarray | None, rng: np.random.Generator):
    # 随机剪枝 baseline：用于验证 Gate/attention/anchor 是否真的比随机选择更有意义。
    return topk_mask(rng.standard_normal(n_vis).astype(np.float32), keep_ratio, cam_ids=cam_ids, per_camera=True)


def mse(a, b) -> float:
    # 离线 oracle MSE 中使用的动作差异度量。
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(np.mean((a - b) ** 2))
