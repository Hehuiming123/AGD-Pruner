#!/usr/bin/env python3
"""Dataset helpers for PI0.5/OpenPI pruning preparation."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Iterator

from openpi.training import checkpoints
from openpi.training import config as _config
from openpi.training import data_loader


DEFAULT_PI05_CHECKPOINT_CACHE = Path("checkpoints/pi05_libero")


def pi05_train_config():
    return _config.get_config("pi05_libero")


def pi05_data_config(checkpoint_dir: str | Path = DEFAULT_PI05_CHECKPOINT_CACHE):
    cfg = pi05_train_config()
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    if data_config.asset_id is None:
        raise ValueError("PI0.5 LIBERO data config has no asset_id")
    norm_stats = checkpoints.load_norm_stats(Path(checkpoint_dir) / "assets", data_config.asset_id)
    return dataclasses.replace(data_config, norm_stats=norm_stats)


def create_pi05_raw_dataset():
    cfg = pi05_train_config()
    data_config = pi05_data_config()
    return data_loader.create_torch_dataset(data_config, cfg.model.action_horizon, cfg.model)


def create_pi05_model_dataset():
    cfg = pi05_train_config()
    data_config = pi05_data_config()
    raw = data_loader.create_torch_dataset(data_config, cfg.model.action_horizon, cfg.model)
    return data_loader.transform_dataset(raw, data_config)


def deterministic_indices(length: int, count: int, *, offset: int = 0, stride: int | None = None) -> list[int]:
    if count <= 0:
        return []
    if stride is None:
        stride = max(1, length // count)
    out = []
    i = int(offset)
    while len(out) < count and i < length:
        out.append(i)
        i += int(stride)
    return out[:count]


def iter_model_samples(count: int, *, offset: int = 0, stride: int | None = None) -> Iterator[tuple[int, dict]]:
    ds = create_pi05_model_dataset()
    for idx in deterministic_indices(len(ds), count, offset=offset, stride=stride):
        yield idx, ds[idx]

