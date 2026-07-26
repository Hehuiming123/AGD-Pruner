#!/usr/bin/env python3
"""Layer-pruning and KV-cache adapters for PI0.5/OpenPI.

OpenPI's PI0.5 Gemma backbone is implemented with ``flax.linen.scan`` over
layers.  That is excellent for memory/compile behavior, but JAX scan keeps
carry shapes invariant, so a true FastV-style "delete tokens after layer K and
make all later layers shorter" path requires an unrolled Gemma module with
per-layer parameter access.

This module therefore provides two explicit adapter families:

1. pre-LLM pruning, implemented in ``openpi_adapter.py`` by shortening prefix
   tokens before the first LLM call.
2. true KV-cache pruning, implemented here by slicing the actual per-layer
   prefix KV cache before Flow-Matching action-suffix decoding.

For layer-pruning methods we expose a strict plan object.  It never silently
falls back to pre-LLM; callers must opt into the shape-preserving masked layer
path or a future unrolled-layer module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

from code_for_analysis.pi05_pruning.schema import Method, SelectorConfig


@dataclass(frozen=True)
class LayerPruningPlan:
    method: Method
    prune_rate: float
    prune_layer: int
    mode: str
    shape_reducing: bool
    note: str

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["method"] = self.method.value
        return out


def make_layer_pruning_plan(config: SelectorConfig, *, depth: int = 18) -> LayerPruningPlan:
    method = config.method
    if method == Method.FASTV_LAYER:
        layer = int(config.extra.get("fastv_k", config.extra.get("prune_layer", 3)))
        note = "FastV-style layer trigger after early visual-attention layers."
    elif method == Method.VLA_PRUNER_LAYER:
        layer = int(config.extra.get("vla_pruner_layer", config.extra.get("prune_layer", depth // 2)))
        note = "VLA-Pruner-style layer trigger inside the language backbone."
    else:
        raise ValueError(f"{method.value} is not a layer-pruning method")
    layer = max(0, min(depth - 1, layer))
    return LayerPruningPlan(
        method=method,
        prune_rate=float(config.prune_rate),
        prune_layer=layer,
        mode="shape_reducing_unrolled_layer_pruning",
        shape_reducing=True,
        note=(
            note
            + " Uses the StarVLA unrolled Gemma adapter to physically shorten prefix tokens after the trigger layer."
        ),
    )


def kv_keep_indices(prefix_len: int, visual_indices: list[int], visual_keep: np.ndarray) -> np.ndarray:
    visual_indices_np = np.asarray(visual_indices, dtype=np.int64)
    visual_keep = np.asarray(visual_keep, dtype=bool).reshape(-1)
    if visual_indices_np.size != visual_keep.size:
        raise ValueError(f"visual_keep={visual_keep.size}, visual_indices={visual_indices_np.size}")
    keep = np.ones(int(prefix_len), dtype=bool)
    keep[visual_indices_np] = visual_keep
    return np.nonzero(keep)[0].astype(np.int32)


def compress_gemma_kv_cache(kv_cache, keep_idx: np.ndarray):
    """Slice OpenPI Gemma KV cache along prefix time dimension.

    Non-fast PI0.5 returns ``(k, v)`` where each tensor has shape
    ``[layers, batch, time, kv_heads, head_dim]``.
    """
    keep_idx = jnp.asarray(keep_idx, dtype=jnp.int32)
    k, v = kv_cache
    if k.ndim != 5 or v.ndim != 5:
        raise ValueError(f"Expected non-fast Gemma KV cache [L,B,T,K,H], got {k.shape} and {v.shape}")
    return jnp.take(k, keep_idx, axis=2), jnp.take(v, keep_idx, axis=2)


def slice_prefix_arrays(prefix_mask, prefix_ar_mask, keep_idx: np.ndarray):
    keep_idx_j = jnp.asarray(keep_idx, dtype=jnp.int32)
    return prefix_mask[:, keep_idx_j], prefix_ar_mask[keep_idx_j]


def kv_cache_metadata(config: SelectorConfig, visual_keep: np.ndarray, keep_idx: np.ndarray) -> dict[str, Any]:
    return {
        "method": config.method.value,
        "position": config.resolved_position().value,
        "prune_rate": float(config.prune_rate),
        "kv_cache_pruning": True,
        "num_visual_tokens": int(visual_keep.size),
        "num_visual_kept": int(np.asarray(visual_keep, dtype=bool).sum()),
        "compressed_prefix_len": int(len(keep_idx)),
        "note": "KV cache was built by the original PI0.5 prefix pass, then per-layer K/V tensors were sliced before suffix decoding.",
    }
