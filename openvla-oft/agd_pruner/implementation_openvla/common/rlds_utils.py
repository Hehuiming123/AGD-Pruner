#!/usr/bin/env python3
"""RLDS helpers for OpenVLA-OFT causal-pruning label generation."""

from __future__ import annotations

import hashlib
import os
from typing import Dict, List, Optional

import numpy as np


SUITE_TO_DATASET = {
    "libero_spatial": "libero_spatial_no_noops",
    "libero_object": "libero_object_no_noops",
    "libero_goal": "libero_goal_no_noops",
    "libero_10": "libero_10_no_noops",
}


def tensor_to_numpy(x):
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.array(x)


def tensor_to_text(x, default: str = "perform the task") -> str:
    if x is None:
        return default
    value = tensor_to_numpy(x)
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
        if isinstance(value, bytes):
            return value.decode("utf-8")
    return str(value)


def decode_image(image_tensor) -> Optional[np.ndarray]:
    import cv2

    try:
        arr = tensor_to_numpy(image_tensor)
        if arr.ndim == 0:
            return None
        if arr.dtype == np.uint8 and arr.ndim == 3:
            return arr
        if arr.ndim == 1:
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            return arr.astype(np.uint8, copy=False)
    except Exception:
        return None
    return None


def image_sha1(image: np.ndarray) -> str:
    arr = np.ascontiguousarray(image)
    h = hashlib.sha1()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def iter_rlds_episodes(data_dir: str, suite: str):
    import tensorflow_datasets as tfds

    ds_name = SUITE_TO_DATASET.get(suite, f"{suite}_no_noops")
    ds_path = os.path.join(data_dir, ds_name, "1.0.0")
    builder = tfds.builder_from_directory(ds_path)
    return ds_name, ds_path, builder.as_dataset(split="train")


def extract_step_payload(step) -> Optional[Dict]:
    obs = step["observation"]
    primary = decode_image(obs["image"])
    wrist = decode_image(obs["wrist_image"])
    if primary is None or wrist is None:
        return None
    state_tensor = obs.get("state")
    if state_tensor is not None:
        state = np.asarray(tensor_to_numpy(state_tensor), dtype=np.float32).reshape(-1)
    else:
        state = np.zeros(8, dtype=np.float32)
    if state.size < 8:
        state = np.pad(state, (0, 8 - state.size))
    state = state[:8].astype(np.float32)
    return {
        "images": [primary, wrist],
        "instruction": tensor_to_text(step.get("language_instruction"), default="perform the task"),
        "state": state,
    }


def sample_indices(num_steps: int, samples_per_episode: int, skip_first: int = 0, skip_last: int = 0) -> List[int]:
    start = min(max(0, skip_first), max(0, num_steps - 1))
    end = max(start + 1, num_steps - max(0, skip_last))
    candidates = np.arange(start, end, dtype=np.int64)
    if candidates.size <= samples_per_episode:
        return [int(x) for x in candidates]
    picks = np.linspace(0, candidates.size - 1, samples_per_episode).round().astype(np.int64)
    return [int(candidates[i]) for i in picks]


def normalize_scores(scores: np.ndarray) -> Dict[str, np.ndarray]:
    s = np.asarray(scores, dtype=np.float32).reshape(-1)
    s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    s = np.maximum(s, 0.0)
    total = float(s.sum())
    max_v = float(s.max()) if s.size else 0.0
    log_s = np.log1p(s)
    log_total = float(log_s.sum())
    return {
        "raw": s.astype(np.float32),
        "sum_norm": (s / (total + 1e-12)).astype(np.float32),
        "max_norm": (s / (max_v + 1e-12)).astype(np.float32),
        "log1p_sum_norm": (log_s / (log_total + 1e-12)).astype(np.float32),
    }


def normalize_expert_actions(raw_actions: np.ndarray, action_stats: Dict, mode: str = "q99") -> np.ndarray:
    raw = np.asarray(raw_actions, dtype=np.float32)
    if mode == "bounds":
        high = np.asarray(action_stats["max"], dtype=np.float32)
        low = np.asarray(action_stats["min"], dtype=np.float32)
    else:
        high = np.asarray(action_stats["q99"], dtype=np.float32)
        low = np.asarray(action_stats["q01"], dtype=np.float32)
    mask = np.asarray(action_stats.get("mask", np.ones_like(high, dtype=bool)), dtype=bool)
    norm = np.where(mask, 2.0 * (raw - low) / (high - low + 1e-8) - 1.0, raw)
    return np.clip(norm, -1.0, 1.0).astype(np.float32)


def expert_action_chunk(steps, step_index: int, chunk_len: int, action_stats: Dict, mode: str = "q99") -> Dict:
    actions, valid = [], []
    for j in range(chunk_len):
        idx = min(step_index + j, len(steps) - 1)
        actions.append(np.asarray(tensor_to_numpy(steps[idx]["action"]), dtype=np.float32).reshape(-1)[:7])
        valid.append(float(step_index + j < len(steps)))
    raw = np.stack(actions, axis=0).astype(np.float32)
    norm = normalize_expert_actions(raw, action_stats, mode)
    return {"expert_action_raw": raw, "expert_action_norm": norm, "expert_action_valid_mask": np.asarray(valid, np.float32)}
