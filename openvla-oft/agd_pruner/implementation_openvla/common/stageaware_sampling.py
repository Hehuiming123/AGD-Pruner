#!/usr/bin/env python3
"""Stage-aware RLDS frame sampling for OpenVLA-OFT label generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


EVENT_CONFIGS: Dict[str, Dict[str, int]] = {
    "libero_spatial": {"uniform": 20, "n_action": 2, "n_gripper": 2, "n_dir": 1, "n_tail": 0},
    "libero_object": {"uniform": 20, "n_action": 2, "n_gripper": 2, "n_dir": 1, "n_tail": 0},
    "libero_goal": {"uniform": 20, "n_action": 3, "n_gripper": 3, "n_dir": 1, "n_tail": 3},
    "libero_10": {"uniform": 30, "n_action": 6, "n_gripper": 5, "n_dir": 3, "n_tail": 6},
}


@dataclass(frozen=True)
class StageAwareFrame:
    index: int
    reason: str
    rank: int
    target_count: int
    actual_count: int
    short_trajectory: bool


def target_count(suite: str) -> int:
    cfg = EVENT_CONFIGS[suite]
    return int(cfg["uniform"] + sum(v for k, v in cfg.items() if k.startswith("n_")))


def scaled_event_config(suite: str, target_override: int | None = None) -> Dict[str, int]:
    """Return a stage-aware sampling config with the same spirit at a smaller budget.

    The full configuration is 20 uniform + events for the short suites and
    30 uniform + events for LIBERO-10.  For label-scale ablations we still want
    every episode represented, but with fewer frames per episode.  This helper
    preserves a uniform/event mix instead of taking a prefix of episodes.
    """

    cfg = dict(EVENT_CONFIGS[suite])
    if target_override is None:
        return cfg
    target = max(0, int(target_override))
    full_target = target_count(suite)
    if target >= full_target:
        return cfg
    if target <= 0:
        return {"uniform": 0, "n_action": 0, "n_gripper": 0, "n_dir": 0, "n_tail": 0}

    event_keys = ["n_action", "n_gripper", "n_dir", "n_tail"]
    full_uniform = int(cfg["uniform"])
    full_events = sum(int(cfg[k]) for k in event_keys)
    if target == 1:
        return {"uniform": 1, "n_action": 0, "n_gripper": 0, "n_dir": 0, "n_tail": 0}

    # Keep at least one uniform anchor, but reserve event slots whenever the
    # target budget allows it.  This maintains the original uniform+key-frame
    # sampling principle under 2K/5K/10K/20K/30K label-scale ablations.
    uniform = int(round(target * full_uniform / max(full_target, 1)))
    uniform = min(target - 1, max(1, uniform))
    event_budget = max(0, target - uniform)

    out = {"uniform": uniform}
    weights = np.asarray([int(cfg[k]) for k in event_keys], dtype=np.float32)
    if event_budget > 0 and float(weights.sum()) > 0:
        raw = event_budget * weights / float(weights.sum())
        counts = np.floor(raw).astype(int)
        remainder = int(event_budget - counts.sum())
        if remainder > 0:
            order = np.argsort(raw - counts)[::-1]
            for idx in order[:remainder]:
                counts[int(idx)] += 1
        for k, v in zip(event_keys, counts.tolist()):
            out[k] = int(v)
    else:
        for k in event_keys:
            out[k] = 0
    return out


def uniform_indices(num_steps: int, samples_per_episode: int, skip_first: int = 0, skip_last: int = 0) -> np.ndarray:
    start = max(0, int(skip_first))
    end = num_steps - 1 - max(0, int(skip_last))
    if end < start:
        return np.array([], dtype=np.int64)
    n = min(int(samples_per_episode), end - start + 1)
    return np.unique(np.linspace(start, end, n, dtype=np.int64))


def _action_change(actions: np.ndarray) -> np.ndarray:
    if actions.ndim < 2 or actions.shape[1] < 3:
        return np.zeros(len(actions), dtype=np.float32)
    return np.linalg.norm(np.diff(actions[:, :6], axis=0, prepend=actions[:1, :6]), axis=-1)


def _gripper_change(actions: np.ndarray) -> np.ndarray:
    if actions.ndim < 2 or actions.shape[1] < 7:
        return np.zeros(len(actions), dtype=np.float32)
    return np.abs(np.diff(actions[:, -1], prepend=actions[:1, -1]))


def _direction_change(actions: np.ndarray) -> np.ndarray:
    if actions.ndim < 2 or actions.shape[1] < 6:
        return np.zeros(len(actions), dtype=np.float32)
    v = actions[:, :6] + 1e-8
    vn = v / np.linalg.norm(v, axis=-1, keepdims=True)
    vp = np.roll(vn, 1, axis=0)
    vp[0] = vn[0]
    return 1.0 - np.sum(vn * vp, axis=-1)


def _event_indices(actions: np.ndarray, cfg: Dict[str, int], start: int, end: int) -> Dict[int, str]:
    pool: Dict[int, str] = {}
    for key, fn, label in [
        ("n_action", _action_change, "action_change"),
        ("n_gripper", _gripper_change, "gripper_change"),
        ("n_dir", _direction_change, "direction_change"),
    ]:
        n = int(cfg.get(key, 0))
        if n <= 0:
            continue
        scores = fn(actions)
        for i in np.argsort(scores)[::-1][: n * 3]:
            ii = int(i)
            if start <= ii <= end and ii not in pool:
                pool[ii] = label

    n_tail = int(cfg.get("n_tail", 0))
    if n_tail > 0 and end >= start:
        tail_start = max(start, int((end + 1) * 0.7))
        for i in np.linspace(tail_start, end, n_tail * 2, dtype=int):
            ii = int(i)
            if start <= ii <= end and ii not in pool:
                pool[ii] = "tail"

    expanded: Dict[int, str] = {}
    for i in sorted(pool):
        for d in (-1, 0, 1):
            ni = int(i + d)
            if start <= ni <= end and ni not in expanded:
                expanded[ni] = pool[i]
    return expanded


def sample_stageaware_frames(
    actions: np.ndarray,
    suite: str,
    skip_first: int = 0,
    skip_last: int = 0,
    target_override: int | None = None,
) -> List[StageAwareFrame]:
    """Return deterministic stage-aware frames aligned with the PI0.5 policy."""

    if suite not in EVENT_CONFIGS:
        raise KeyError(f"Unknown suite for stage-aware sampling: {suite}")

    actions = np.asarray(actions, dtype=np.float32)
    total_steps = int(len(actions))
    start = max(0, int(skip_first))
    end = total_steps - 1 - max(0, int(skip_last))
    if end < start:
        return []

    cfg = scaled_event_config(suite, target_override)
    target = int(target_count(suite) if target_override is None else max(0, int(target_override)))
    if target <= 0:
        return []
    valid_len = end - start + 1
    uni = set(int(i) for i in uniform_indices(total_steps, int(cfg["uniform"]), skip_first, skip_last))
    events = _event_indices(actions, cfg, start, end)
    all_idx = sorted(uni | set(events.keys()))

    if len(all_idx) > target:
        buckets = np.array_split(np.arange(start, end + 1), 5)
        kept = set()
        per_bucket = max(1, target // 5)
        for bucket in buckets:
            if len(bucket) == 0:
                continue
            b0, b1 = int(bucket[0]), int(bucket[-1])
            b_set = [(i, i in uni, events.get(i, "")) for i in all_idx if b0 <= i <= b1]
            b_set.sort(key=lambda x: (not x[1], x[2] == ""))
            kept.update(i for i, _, _ in b_set[:per_bucket])
        all_idx = sorted(kept)[:target]

    used = set(all_idx)
    if len(all_idx) < target and valid_len >= target:
        for fn in (_action_change, _gripper_change, _direction_change):
            if len(all_idx) >= target:
                break
            scores = fn(actions)
            for i in np.argsort(scores)[::-1]:
                ii = int(i)
                if ii not in used and start <= ii <= end:
                    all_idx.append(ii)
                    used.add(ii)
                    if len(all_idx) >= target:
                        break

        if len(all_idx) < target:
            tail_start = max(start, int((end + 1) * 0.7))
            rem_tail = sorted(set(range(tail_start, end + 1)) - used)
            need = target - len(all_idx)
            step = max(1, len(rem_tail) // need) if rem_tail else 1
            for i in rem_tail[::step]:
                if len(all_idx) >= target:
                    break
                all_idx.append(int(i))
                used.add(int(i))

        if len(all_idx) < target:
            for uni_i in sorted(uni):
                if len(all_idx) >= target:
                    break
                for d in (1, -1, 2, -2):
                    ni = int(uni_i + d)
                    if start <= ni <= end and ni not in used:
                        all_idx.append(ni)
                        used.add(ni)
                        if len(all_idx) >= target:
                            break

        if len(all_idx) < target:
            rem = sorted(set(range(start, end + 1)) - used)
            need = target - len(all_idx)
            step = max(1, len(rem) // need) if rem else 1
            for i in rem[::step]:
                if len(all_idx) >= target:
                    break
                all_idx.append(int(i))
                used.add(int(i))

    all_idx = sorted(all_idx)[:target]
    actual = len(all_idx)
    short = actual < target
    out: List[StageAwareFrame] = []
    for rank, i in enumerate(all_idx):
        if i in uni:
            reason = "uniform"
        elif i in events:
            reason = events[i]
        else:
            reason = "backfill"
        out.append(
            StageAwareFrame(
                index=int(i),
                reason=reason,
                rank=int(rank),
                target_count=int(target),
                actual_count=int(actual),
                short_trajectory=bool(short),
            )
        )
    return out
