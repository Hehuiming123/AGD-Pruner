"""Fixed-budget complementary token selection for causal VLA pruning.

The selector upgrades plain causal Top-K without changing the number of kept
visual tokens.  It can combine three inference-time signals:

* redundancy-aware MMR selection;
* cross-view budget allocation and novelty bonus;
* temporal causal memory bonus.

All expensive tensor work stays on the same torch device as the visual tokens.
Only the final boolean mask is moved to CPU because the existing pruning model

0expects a NumPy mask.

中文说明：
这个文件实现的是“固定 token 预算”的互补选择器。它的核心约束是：

1. Gate 给出每个视觉 token 的 causal score，仍然是主排序信号。
2. 互补模块只改变“选哪些 token”，不改变“总共保留多少 token”。
3. 所有选择都发生在 LLM forward 之前，因此是真删除 token，可用于真实加速。

目前支持的互补思想：

* MMR/feature density/spatial NMS：降低高分 token 的冗余，避免保留一堆相似或相邻重复 token。
* View complement/floor：在总预算固定时，让两个相机视角的预算可以按 sensitivity mass 流动，同时防止某个视角被删空。
* Temporal causal memory：给上一帧重要 token 或其邻域一点加分，降低连续控制中的 mask 抖动。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from causal_pruning.common.masks import target_keep_count


@dataclass
class ComplementarySelectorConfig:
    # 是否启用“去冗余选择”。开启后不再直接 causal top-k，而是用
    # redundancy_mode 指定的策略在 causal 候选池内做二次筛选。
    enable_redundancy: bool = False

    # 是否启用跨视角预算分配。开启后，总 K 不变，但 K 会被动态分配到不同 camera/view。
    enable_view_complement: bool = False

    # 是否启用时序记忆。开启后只给当前分数加 memory bonus，不改变 K。
    enable_temporal_memory: bool = False

    # greedy: 标准 MMR，效果强但 K-step 循环较慢。
    # density: 一次性特征密度惩罚，近似 MMR，速度更快。
    # spatial_nms: 网格空间 NMS，惩罚局部扎堆 token，速度轻。
    redundancy_mode: str = "greedy"

    # 候选池大小为 candidate_ratio * K。候选池越大越充分，但 selector latency 越高。
    candidate_ratio: float = 2.0

    # 去冗余惩罚强度。过大可能牺牲 causal 高分 token，过小则接近原始 Gate top-k。
    lambda_redundancy: float = 0.10

    # density/spatial_nms 中每个 token 只看 top-r 个最相似/最近邻居估计冗余。
    density_top_r: int = 8

    # spatial_nms 中高斯空间核的尺度。越小只惩罚很近的邻居，越大惩罚更大区域的扎堆。
    spatial_sigma: float = 0.10

    # 跨视角 novelty 加权。当前大多数实验设为 0，只使用 view budget/floor。
    lambda_view: float = 0.05

    # temporal memory 加权。只影响排序，不影响最终 token 数。
    lambda_memory: float = 0.10

    # 记忆衰减，越大越相信上一帧，越小越快适应当前帧。
    memory_decay: float = 0.80

    # 上一帧 token 对当前帧邻域的影响半径，基于归一化 2D token 坐标。
    memory_neighbor_radius: float = 0.08

    # 每个视角最少保留 token 数；-1 表示使用 min_view_budget_share。
    min_tokens_per_view: int = -1

    # 每个视角最低预算比例，避免 global top-k 把某个 camera 几乎删空。
    min_view_budget_share: float = 0.20

    # 是否先把 Gate 分数归一化到 [0, 1]，便于和 memory/novelty 等不同尺度信号相加。
    normalize_scores: bool = True


class ComplementarySelectorState:
    """Per-stream state for temporal causal memory.

    The state stores a decayed memory score and the previous selected mask.
    It never changes the current frame budget; it only adds a ranking bonus.
    """

    def __init__(self):
        self.memory_scores: torch.Tensor | None = None
        self.prev_mask: torch.Tensor | None = None

    def reset(self):
        # 新 episode 或 token 数变化时清空历史，避免把上一条轨迹的 mask 带到新轨迹。
        self.memory_scores = None
        self.prev_mask = None


def _as_1d_tensor(x, *, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().to(device=device, dtype=dtype).reshape(-1)
    return torch.as_tensor(x, device=device, dtype=dtype).reshape(-1)


def _normalize_scores(scores: torch.Tensor) -> torch.Tensor:
    # 将任意尺度分数压到 [0, 1]。梯度因果标签/Gate logit 尺度可能很尖，
    # 归一化后和 redundancy、view novelty、memory bonus 更容易组合。
    scores = torch.nan_to_num(scores.float(), nan=0.0, posinf=0.0, neginf=0.0)
    lo = scores.min()
    hi = scores.max()
    if torch.isclose(hi, lo):
        return torch.zeros_like(scores)
    return (scores - lo) / (hi - lo).clamp_min(1e-8)


def _make_mask(n: int, idx: torch.Tensor, device: torch.device) -> torch.Tensor:
    mask = torch.zeros(n, dtype=torch.bool, device=device)
    if idx.numel() > 0:
        mask[idx.long()] = True
    return mask


def _topk_indices(scores: torch.Tensor, k: int) -> torch.Tensor:
    k = max(0, min(int(k), int(scores.numel())))
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    if k >= scores.numel():
        return torch.arange(scores.numel(), device=scores.device, dtype=torch.long)
    return torch.topk(scores, k=k, largest=True, sorted=False).indices


def _exact_budget_from_indices(
    selected: torch.Tensor,
    scores: torch.Tensor,
    k: int,
    candidate_fallback: torch.Tensor | None = None,
) -> torch.Tensor:
    """Trim/fill indices so the returned set has exactly k unique elements."""
    # 所有互补策略最后都必须经过这里校准预算：
    # - 如果某个策略选多了，就按最终 scores 截断到 k。
    # - 如果因为去重/候选池不足选少了，就按 fallback 或全局 scores 补齐。
    # 这样保证 prune50/prune70/prune90 与原始 Gate 的保留 token 数完全一致。
    k = max(0, min(int(k), int(scores.numel())))
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    selected = torch.unique(selected.long())
    if selected.numel() > k:
        keep = _topk_indices(scores[selected], k)
        return selected[keep]
    if selected.numel() == k:
        return selected

    chosen = _make_mask(scores.numel(), selected, scores.device)
    need = k - int(selected.numel())
    if candidate_fallback is not None and candidate_fallback.numel() > 0:
        fallback_scores = scores[candidate_fallback.long()].masked_fill(chosen[candidate_fallback.long()], -torch.inf)
        fill = candidate_fallback.long()[_topk_indices(fallback_scores, need)]
    else:
        fill_scores = scores.masked_fill(chosen, -torch.inf)
        fill = _topk_indices(fill_scores, need)
    if fill.numel() > 0:
        selected = torch.cat([selected, fill.long()])
    return selected[:k]


def _view_budgets_by_mass(
    scores: torch.Tensor,
    cam_ids: torch.Tensor,
    total_k: int,
    *,
    min_tokens_per_view: int = -1,
    min_view_budget_share: float = 0.20,
) -> dict[int, int]:
    # 在固定总 K 下，为每个 camera/view 分配预算。
    # 设计原则：
    # 1. 先给每个视角一个安全 floor，避免某个视角被 global top-k 删空。
    # 2. 剩余预算按该视角 sensitivity mass 分配。某个视角当前更影响动作，就给它更多 token。
    # 3. 处理 rounding，保证各视角 K_c 之和严格等于 total_k。
    cams = torch.unique(cam_ids.long()).tolist()
    if len(cams) <= 1:
        return {int(cams[0]) if cams else 0: int(total_k)}

    groups = {int(c): torch.nonzero(cam_ids == int(c), as_tuple=True)[0] for c in cams}
    total_k = int(total_k)
    if min_tokens_per_view >= 0:
        base_floor = int(min_tokens_per_view)
    else:
        base_floor = int(np.floor(total_k * float(min_view_budget_share)))
    floors = {c: min(int(groups[c].numel()), max(0, base_floor)) for c in groups}
    if sum(floors.values()) > total_k:
        # 如果 floor 设置过高导致所有 floor 加起来超过总 K，
        # 就退回到可行的近似均分，并把余数给该视角内最高 causal score 更高的 camera。
        base = total_k // len(cams)
        rem = total_k - base * len(cams)
        order = sorted(cams, key=lambda c: float(scores[groups[int(c)]].max().item()), reverse=True)
        floors = {int(c): min(int(groups[int(c)].numel()), base) for c in cams}
        for c in order[:rem]:
            c = int(c)
            if floors[c] < groups[c].numel():
                floors[c] += 1

    budgets = dict(floors)
    remaining = total_k - sum(budgets.values())
    if remaining <= 0:
        return budgets

    masses = {}
    for c, idx in groups.items():
        if budgets[c] >= idx.numel():
            masses[c] = 0.0
        else:
            # sensitivity mass 表示该视角当前整体动作敏感性强弱。
            # 用 clamp_min(0) 是为了避免极端归一化/加权后负值影响预算分配。
            masses[c] = float(scores[idx].clamp_min(0).sum().item())
    total_mass = sum(masses.values())
    if total_mass <= 1e-8:
        masses = {c: float(scores[groups[c]].max().item()) if budgets[c] < groups[c].numel() else 0.0 for c in groups}
        total_mass = sum(max(0.0, x) for x in masses.values())

    raw = {}
    if total_mass <= 1e-8:
        for c in groups:
            raw[c] = remaining / max(1, len(groups))
    else:
        for c in groups:
            raw[c] = remaining * max(0.0, masses[c]) / total_mass

    add = {c: min(int(groups[c].numel()) - budgets[c], int(np.floor(raw[c]))) for c in groups}
    for c, v in add.items():
        budgets[c] += max(0, v)
    left = total_k - sum(budgets.values())
    if left > 0:
        order = sorted(groups.keys(), key=lambda c: raw[c] - np.floor(raw[c]), reverse=True)
        while left > 0:
            progressed = False
            for c in order:
                if budgets[c] < groups[c].numel():
                    budgets[c] += 1
                    left -= 1
                    progressed = True
                    if left <= 0:
                        break
            if not progressed:
                break
    return budgets


def cross_view_novelty_scores(
    token_features: torch.Tensor,
    cam_ids: torch.Tensor,
) -> torch.Tensor:
    """Return novelty_i = 1 - max cosine(token_i, tokens from other views)."""
    # 跨视角 novelty 的直觉：
    # 如果某个 token 和另一个视角里的 token 很像，说明它可能被另一个视角替代；
    # 如果它和其他视角都不相似，则可能提供独特视角信息，适合被保护。
    feats = F.normalize(token_features.float(), dim=-1)
    cam_ids = cam_ids.long().reshape(-1)
    n = feats.shape[0]
    novelty = torch.zeros(n, dtype=torch.float32, device=feats.device)
    cams = torch.unique(cam_ids).tolist()
    if len(cams) <= 1:
        return novelty
    for cam in cams:
        cur = torch.nonzero(cam_ids == int(cam), as_tuple=True)[0]
        oth = torch.nonzero(cam_ids != int(cam), as_tuple=True)[0]
        if cur.numel() == 0 or oth.numel() == 0:
            continue
        sim = feats[cur] @ feats[oth].T
        novelty[cur] = 1.0 - sim.max(dim=1).values
    return _normalize_scores(novelty)


def temporal_memory_bonus(
    scores: torch.Tensor,
    cam_ids: torch.Tensor,
    positions: torch.Tensor,
    state: ComplementarySelectorState | None,
    *,
    reset: bool = False,
    memory_decay: float = 0.80,
    neighbor_radius: float = 0.08,
) -> torch.Tensor:
    """Build a fixed-budget temporal bonus from previous causal selections."""
    # Temporal memory 只做“排序加分”，不增加 token 数：
    # - state.memory_scores 保存上一帧/历史帧累积的重要性。
    # - state.prev_mask 保存上一帧最终保留的 token。
    # - 当前帧同 camera、同位置或邻近位置 token 获得 bonus，
    #   使 mask 随任务推进更平滑，减少一帧一变的抖动。
    if state is None:
        return torch.zeros_like(scores)
    if reset or state.memory_scores is None or state.memory_scores.shape != scores.shape:
        state.reset()

    if state.memory_scores is None:
        return torch.zeros_like(scores)

    bonus = float(memory_decay) * state.memory_scores.to(device=scores.device, dtype=torch.float32)
    prev = state.prev_mask
    if prev is None or prev.shape != scores.shape or not bool(prev.any()):
        return bonus

    prev = prev.to(device=scores.device, dtype=torch.bool)
    cam_ids = cam_ids.long().reshape(-1)
    pos = positions.float().reshape(scores.numel(), -1)
    influence = torch.zeros_like(scores)
    radius = max(float(neighbor_radius), 1e-6)
    for cam in torch.unique(cam_ids).tolist():
        # 每个 camera 独立计算邻域，避免 wrist token 错误继承 global-view token 的记忆。
        idx = torch.nonzero(cam_ids == int(cam), as_tuple=True)[0]
        prev_idx = idx[prev[idx]]
        if idx.numel() == 0 or prev_idx.numel() == 0:
            continue
        dist = torch.cdist(pos[idx], pos[prev_idx])
        nearest = dist.min(dim=1).values
        influence[idx] = torch.exp(-nearest / radius)
    return _normalize_scores(bonus + influence)


def redundancy_aware_select_indices(
    token_features: torch.Tensor,
    causal_scores: torch.Tensor,
    k: int,
    *,
    lambda_redundancy: float = 0.10,
    candidate_ratio: float = 2.0,
    preselected: torch.Tensor | None = None,
) -> torch.Tensor:
    """MMR-style greedy selection inside a causal candidate pool."""
    # 标准 MMR 版本：
    # 1. 先取 causal top-(candidate_ratio*K) 作为候选池，避免在全部 token 上做昂贵贪心。
    # 2. 第一个 token 仍选 causal 最高的。
    # 3. 后续每一步选择 causal_score - lambda * max_similarity_to_selected 最大的 token。
    # 4. 因此它同时偏好“动作敏感”与“非冗余”。
    scores = causal_scores.float().reshape(-1)
    n = int(scores.numel())
    k = max(0, min(int(k), n))
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    if k >= n:
        return torch.arange(n, device=scores.device, dtype=torch.long)

    preselected = (
        torch.empty(0, dtype=torch.long, device=scores.device)
        if preselected is None
        else torch.unique(preselected.long().to(scores.device))
    )
    candidate_k = max(k, min(n, int(round(float(candidate_ratio) * k))))
    candidate = _topk_indices(scores, candidate_k)
    # preselected 用于和 anchor/view floor 等机制组合时强制带入某些安全 token。
    if preselected.numel() > 0:
        candidate = torch.unique(torch.cat([candidate, preselected]))

    feats = F.normalize(token_features.float(), dim=-1)
    cand_feats = feats[candidate]
    cand_scores = scores[candidate]
    selected_local = []
    selected_mask = torch.zeros(candidate.numel(), dtype=torch.bool, device=scores.device)

    if preselected.numel() > 0:
        keep_pre = preselected[torch.isin(preselected, candidate)]
        for idx in keep_pre.tolist():
            local = torch.nonzero(candidate == int(idx), as_tuple=True)[0]
            if local.numel() and not bool(selected_mask[local[0]]):
                selected_local.append(int(local[0].item()))
                selected_mask[local[0]] = True
                if len(selected_local) >= k:
                    break

    if not selected_local:
        first = int(torch.argmax(cand_scores).item())
        selected_local.append(first)
        selected_mask[first] = True

    max_sim = cand_feats @ cand_feats[selected_local[0]]
    if len(selected_local) > 1:
        sim_to_selected = cand_feats @ cand_feats[torch.tensor(selected_local, device=scores.device)].T
        max_sim = sim_to_selected.max(dim=1).values

    while len(selected_local) < k:
        # max_sim 是当前候选 token 到“已选 token 集合”的最大相似度。
        # 相似度越高，说明越冗余，MMR 分数扣得越多。
        mmr = cand_scores - float(lambda_redundancy) * max_sim
        mmr = mmr.masked_fill(selected_mask, -torch.inf)
        nxt = int(torch.argmax(mmr).item())
        if bool(selected_mask[nxt]):
            break
        selected_local.append(nxt)
        selected_mask[nxt] = True
        max_sim = torch.maximum(max_sim, cand_feats @ cand_feats[nxt])

    selected = candidate[torch.tensor(selected_local, dtype=torch.long, device=scores.device)]
    return _exact_budget_from_indices(selected, scores, k, torch.argsort(scores, descending=True))


def density_penalty_select_indices(
    token_features: torch.Tensor,
    causal_scores: torch.Tensor,
    k: int,
    *,
    lambda_redundancy: float = 0.05,
    candidate_ratio: float = 2.0,
    top_r: int = 8,
) -> torch.Tensor:
    """One-shot feature redundancy penalty.

    This is a low-latency alternative to greedy MMR. It computes redundancy
    once inside the causal candidate pool and then performs a single Top-K:

        final_i = causal_i - lambda * mean_top_r_cosine(i).

    It keeps the same fixed budget as causal Top-K, but avoids the K-step
    greedy loop that dominates online latency.
    """
    # 与 greedy MMR 的区别：
    # greedy MMR 每选一个 token 都要更新 max_sim，在线 latency 高；
    # density 只计算一次候选池内部相似度，把“周围有多少相似 token”作为冗余密度，
    # 然后一次 top-k 完成选择。因此速度更适合在线推理。
    scores = causal_scores.float().reshape(-1)
    n = int(scores.numel())
    k = max(0, min(int(k), n))
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    if k >= n:
        return torch.arange(n, device=scores.device, dtype=torch.long)

    candidate_k = max(k, min(n, int(round(float(candidate_ratio) * k))))
    candidate = _topk_indices(scores, candidate_k)
    cand_scores = scores[candidate]
    feats = F.normalize(token_features.float(), dim=-1)
    cand_feats = feats[candidate]
    sim = cand_feats @ cand_feats.T
    sim.fill_diagonal_(-torch.inf)
    # density_i = token_i 与最相似 top-r 邻居的平均相似度。
    # density 越高，说明它位于一团相似 token 中，越容易被替代。
    r = max(1, min(int(top_r), max(1, candidate.numel() - 1)))
    density = sim.topk(k=r, dim=1, largest=True).values.mean(dim=1)
    density = torch.nan_to_num(density, nan=0.0, posinf=0.0, neginf=0.0)
    final_scores = cand_scores - float(lambda_redundancy) * density
    selected = candidate[_topk_indices(final_scores, k)]
    return _exact_budget_from_indices(selected, scores, k, torch.argsort(scores, descending=True))


def spatial_penalty_select_indices(
    positions: torch.Tensor,
    causal_scores: torch.Tensor,
    k: int,
    *,
    lambda_redundancy: float = 0.05,
    candidate_ratio: float = 2.0,
    spatial_sigma: float = 0.10,
    top_r: int = 8,
) -> torch.Tensor:
    """One-shot spatial de-duplication on the token grid.

    It penalizes tokens whose nearby candidate neighbors are also high ranked.
    This is a cheap Grid-NMS style proxy that avoids high-dimensional feature
    cosine and avoids greedy loops.
    """
    # Spatial NMS 的直觉：
    # Gate 可能在一个局部区域给很多 token 高分，但这些 token 感受野高度重叠。
    # 我们在候选池内按 token 网格距离计算局部密度，惩罚“扎堆”的 token，
    # 让同样 K 个 token 覆盖更分散、更完整的任务区域。
    scores = causal_scores.float().reshape(-1)
    n = int(scores.numel())
    k = max(0, min(int(k), n))
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    if k >= n:
        return torch.arange(n, device=scores.device, dtype=torch.long)

    candidate_k = max(k, min(n, int(round(float(candidate_ratio) * k))))
    candidate = _topk_indices(scores, candidate_k)
    cand_scores = scores[candidate]
    pos = positions.float().reshape(n, -1)
    cand_pos = pos[candidate]
    dist = torch.cdist(cand_pos, cand_pos)
    sigma = max(float(spatial_sigma), 1e-6)
    # 高斯核把空间距离转成“邻近冗余强度”。
    # 距离越近，kernel 越大，最终被扣分越多。
    kernel = torch.exp(-(dist * dist) / (2.0 * sigma * sigma))
    kernel.fill_diagonal_(0.0)
    r = max(1, min(int(top_r), max(1, candidate.numel() - 1)))
    density = kernel.topk(k=r, dim=1, largest=True).values.mean(dim=1)
    density = _normalize_scores(density)
    final_scores = cand_scores - float(lambda_redundancy) * density
    selected = candidate[_topk_indices(final_scores, k)]
    return _exact_budget_from_indices(selected, scores, k, torch.argsort(scores, descending=True))


def redundancy_select_indices(
    token_features: torch.Tensor,
    causal_scores: torch.Tensor,
    k: int,
    *,
    positions: torch.Tensor | None = None,
    mode: str = "greedy",
    lambda_redundancy: float = 0.10,
    candidate_ratio: float = 2.0,
    density_top_r: int = 8,
    spatial_sigma: float = 0.10,
) -> torch.Tensor:
    # 统一入口：server/eval 只需要传 redundancy_mode，
    # 这里负责分发到 greedy MMR、feature density 或 spatial NMS。
    mode = str(mode).lower()
    if mode in {"greedy", "mmr"}:
        return redundancy_aware_select_indices(
            token_features,
            causal_scores,
            k,
            lambda_redundancy=lambda_redundancy,
            candidate_ratio=candidate_ratio,
        )
    if mode in {"density", "feature_density", "one_shot"}:
        return density_penalty_select_indices(
            token_features,
            causal_scores,
            k,
            lambda_redundancy=lambda_redundancy,
            candidate_ratio=candidate_ratio,
            top_r=density_top_r,
        )
    if mode in {"spatial", "spatial_nms", "grid_nms"}:
        if positions is None:
            raise ValueError("positions are required for spatial redundancy mode")
        return spatial_penalty_select_indices(
            positions,
            causal_scores,
            k,
            lambda_redundancy=lambda_redundancy,
            candidate_ratio=candidate_ratio,
            spatial_sigma=spatial_sigma,
            top_r=density_top_r,
        )
    raise ValueError(f"Unknown redundancy_mode: {mode}")


def complementary_select_mask(
    token_features: torch.Tensor,
    causal_scores,
    keep_ratio: float,
    cam_ids,
    *,
    positions: torch.Tensor | None = None,
    state: ComplementarySelectorState | None = None,
    reset: bool = False,
    config: ComplementarySelectorConfig | None = None,
) -> tuple[np.ndarray, dict]:
    """Select a fixed number of tokens using causal complementary signals."""
    # 这是固定预算互补选择器的主入口，在线推理和离线 MSE 都会调用。
    #
    # 输入：
    # - token_features: LM 前视觉 token 特征，用于相似度/冗余估计。
    # - causal_scores: Gate 输出的动作因果敏感性分数，是主排序。
    # - keep_ratio: 当前剪枝率对应的保留比例。
    # - cam_ids: 每个 token 属于哪个 camera/view。
    #
    # 输出：
    # - mask: 最终保留哪些 token。
    # - info: 诊断信息，例如实际保留数、视角预算、平均相似度、temporal IoU。
    config = config or ComplementarySelectorConfig()
    if token_features.dim() == 3:
        token_features = token_features[0]
    token_features = token_features.detach()
    device = token_features.device
    n = int(token_features.shape[0])
    scores_raw = _as_1d_tensor(causal_scores, device=device)
    cam_t = _as_1d_tensor(cam_ids, device=device, dtype=torch.long)
    if positions is None:
        positions = torch.arange(n, device=device, dtype=torch.float32).reshape(n, 1)
    elif positions.dim() == 3:
        positions = positions[0]
    positions = positions.detach().to(device=device, dtype=torch.float32)

    total_k = target_keep_count(n, float(keep_ratio), cam_t.detach().cpu().numpy())
    # total_k 是公平比较的关键：后面所有互补信号都不能改变它。
    # 例如 prune70 时保留 30% token，Gate、SpatialNMS、Semantic 等必须保留同样数量。
    if total_k >= n:
        return np.ones(n, dtype=bool), {"kept_tokens": n, "budget": n, "view_budgets": {}}

    scores = _normalize_scores(scores_raw) if config.normalize_scores else scores_raw.float()
    memory = torch.zeros_like(scores)
    if config.enable_temporal_memory:
        # 时序信号先作为 bonus 加到 causal score 上，后续仍然用固定 K 选择。
        memory = temporal_memory_bonus(
            scores,
            cam_t,
            positions,
            state,
            reset=reset,
            memory_decay=float(config.memory_decay),
            neighbor_radius=float(config.memory_neighbor_radius),
        )
        scores = scores + float(config.lambda_memory) * memory

    novelty = torch.zeros_like(scores)
    if config.enable_view_complement and float(config.lambda_view) != 0.0:
        # view novelty 是可选加分项：鼓励保留跨视角不可替代 token。
        novelty = cross_view_novelty_scores(token_features, cam_t)
        scores = scores + float(config.lambda_view) * novelty

    selected_parts: list[torch.Tensor] = []
    budgets: dict[int, int] = {}
    if config.enable_view_complement:
        # 视角互补模式：先决定每个 camera 分到多少 token，
        # 再在每个 camera 内部用 top-k 或去冗余选择。
        budgets = _view_budgets_by_mass(
            scores,
            cam_t,
            total_k,
            min_tokens_per_view=int(config.min_tokens_per_view),
            min_view_budget_share=float(config.min_view_budget_share),
        )
        for cam, k in budgets.items():
            idx = torch.nonzero(cam_t == int(cam), as_tuple=True)[0]
            if idx.numel() == 0 or k <= 0:
                continue
            if config.enable_redundancy:
                # 视角内去冗余：每个 view 自己做 MMR/density/spatial_nms。
                # 好处是不会让某个 view 的高分区域被另一个 view 的 token 挤掉。
                local_sel = redundancy_select_indices(
                    token_features[idx],
                    scores[idx],
                    int(k),
                    positions=positions[idx],
                    mode=str(config.redundancy_mode),
                    lambda_redundancy=float(config.lambda_redundancy),
                    candidate_ratio=float(config.candidate_ratio),
                    density_top_r=int(config.density_top_r),
                    spatial_sigma=float(config.spatial_sigma),
                )
                selected_parts.append(idx[local_sel])
            else:
                selected_parts.append(idx[_topk_indices(scores[idx], int(k))])
    else:
        if config.enable_redundancy:
            # 全局固定预算去冗余：两个 view 共用一个 K，
            # 适合测试“纯去冗余是否优于 Gate top-k”。
            selected_parts.append(
                redundancy_select_indices(
                    token_features,
                    scores,
                    total_k,
                    positions=positions,
                    mode=str(config.redundancy_mode),
                    lambda_redundancy=float(config.lambda_redundancy),
                    candidate_ratio=float(config.candidate_ratio),
                    density_top_r=int(config.density_top_r),
                    spatial_sigma=float(config.spatial_sigma),
                )
            )
        else:
            # 最基础 baseline：只用 Gate causal score 做 top-k。
            selected_parts.append(_topk_indices(scores, total_k))

    selected = torch.cat(selected_parts) if selected_parts else torch.empty(0, dtype=torch.long, device=device)
    # 任何组合策略最后都强制校正到 exact K，避免因为 union/rounding 导致不公平。
    selected = _exact_budget_from_indices(selected, scores, total_k, torch.argsort(scores, descending=True))
    mask_t = _make_mask(n, selected, device)

    temporal_iou = -1.0
    if state is not None and config.enable_temporal_memory:
        # 更新时序状态，用于下一帧；同时记录相邻帧 mask IoU 作为抖动诊断。
        prev = state.prev_mask
        if prev is not None and prev.shape == mask_t.shape:
            union = torch.logical_or(prev.to(device=device), mask_t).sum().item()
            if union > 0:
                temporal_iou = float(torch.logical_and(prev.to(device=device), mask_t).sum().item() / union)
        state.prev_mask = mask_t.detach().clone()
        state.memory_scores = memory.detach().clone()

    info = {
        "kept_tokens": int(mask_t.sum().item()),
        "budget": int(total_k),
        "view_budgets": {str(k): int(v) for k, v in budgets.items()},
        "mean_selected_similarity": mean_pairwise_cosine(token_features, mask_t),
        "mean_selected_novelty": float(novelty[mask_t].mean().item()) if mask_t.any() and novelty.numel() else 0.0,
        "mean_memory_bonus": float(memory[mask_t].mean().item()) if mask_t.any() and memory.numel() else 0.0,
        "temporal_iou": temporal_iou,
        "enable_redundancy": bool(config.enable_redundancy),
        "redundancy_mode": str(config.redundancy_mode),
        "enable_view_complement": bool(config.enable_view_complement),
        "enable_temporal_memory": bool(config.enable_temporal_memory),
    }
    return mask_t.detach().cpu().numpy().astype(bool), info


def mean_pairwise_cosine(token_features: torch.Tensor, mask: torch.Tensor) -> float:
    # 诊断指标：被选 token 的平均两两余弦相似度。
    # 越低通常说明冗余越少，但过低也可能表示过度分散、丢掉关键区域。
    if token_features.dim() == 3:
        token_features = token_features[0]
    idx = torch.nonzero(mask.to(device=token_features.device, dtype=torch.bool), as_tuple=True)[0]
    if idx.numel() <= 1:
        return 0.0
    feats = F.normalize(token_features[idx].float(), dim=-1)
    sim = feats @ feats.T
    n = int(idx.numel())
    return float((sim.sum() - n).item() / max(1, n * (n - 1)))
