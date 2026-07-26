#!/usr/bin/env python3
"""Shape-reducing unrolled Gemma utilities for PI0.5 layer-pruning latency.

This module is intentionally independent from OpenPI's scanned Gemma module.
OpenPI stores Gemma layers under a scanned parameter tree whose layer dimension
is the first axis of every per-layer parameter.  The helpers below retain the
official rematerialized ``nn.scan`` execution in two segments and physically
shorten the sequence only between those segments.

The implementation is minimal and focused on inference-time layer-pruning
experiments.  It is not a replacement training module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import einops
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.nnx.bridge import variables as bridge_variables

from openpi.models import gemma
from openpi.models.pi0 import make_attn_mask


@dataclass(frozen=True)
class UnrolledPruneResult:
    xs: list[Any]
    kv_cache: tuple[Any, Any]
    keep_idx: Any
    pruned_layer: int
    shape_reducing: bool = True


@dataclass(frozen=True)
class OfficialLayerPruneResult:
    """Prefix result from two official scanned Gemma segments."""

    prefix_output: Any
    kv_cache: tuple[Any, Any]
    prefix_mask: Any
    prefix_ar_mask: Any
    keep_idx: Any
    pruned_layer: int


def _tree_layer(params: Any, layer_idx: int) -> Any:
    """Index layer axis 0 in a scanned parameter subtree."""
    def take(x):
        if hasattr(x, "shape") and len(x.shape) > 0 and x.shape[0] > layer_idx:
            return x[layer_idx]
        return x

    return jax.tree.map(take, params)


def _scanned_layer(params: Any, layer_idx: int, depth: int) -> Any:
    """Take only the scan axis, never a coincident model-width axis."""

    def take(value):
        if hasattr(value, "ndim") and value.ndim > 0 and value.shape[0] == depth:
            return value[layer_idx]
        return value

    return jax.tree.map(take, params)


def _linen_variables(llm) -> Any:
    attrs = {name: getattr(llm, name) for name in llm.linen_attributes}
    return bridge_variables.nnx_attrs_to_linen_vars(attrs)


def _slice_scan_params(params: Any, start: int, stop: int, depth: int) -> Any:
    """Slice only leaves whose leading axis is Gemma's scanned layer axis."""

    def slice_leaf(value):
        if hasattr(value, "ndim") and value.ndim > 0 and value.shape[0] == depth:
            return value[start:stop]
        return value

    return jax.tree.map(slice_leaf, params)


def _official_scanned_blocks(module, length: int):
    """Recreate ``gemma.Module.setup``'s scan exactly for an arbitrary span.

    Calling ``Block.apply`` in a Python loop is *not* numerically identical to
    the official rematerialized ``nn.scan`` path on the released checkpoint.
    Keep this construction in lockstep with ``gemma.Module.setup`` and only
    alter the scanned parameter span.
    """
    if length <= 0:
        raise ValueError("a scanned Gemma segment must contain at least one layer")
    block_cls = nn.remat(
        gemma.Block,
        prevent_cse=False,
        static_argnums=(5,),
        policy=jax.checkpoint_policies.nothing_saveable,
    )
    blocks = nn.scan(
        block_cls,
        variable_axes={"params": 0, "intermediates": 0},
        split_rngs={"params": True, "dropout": True},
        in_axes=(0, nn.broadcast, nn.broadcast, nn.broadcast, nn.broadcast),
        length=length,
    )(
        configs=tuple(module.configs),
        dropout=module.dropout,
        dropout_bdims=module.dropout_bdims,
    )
    return blocks


def unrolled_official_prefix_prune(
    model,
    prefix_tokens,
    prefix_mask,
    prefix_ar_mask,
    visual_indices: list[int],
    visual_keep_mask: np.ndarray,
    *,
    prune_layer: int,
) -> OfficialLayerPruneResult:
    """Run official PaliGemma blocks and delete visual tokens after layer K.

    This is deliberately built from :class:`openpi.models.gemma.Block` rather
    than a hand-written Transformer approximation.  Consequently it uses the
    exact official parameters, RMSNorm, RoPE, attention and feed-forward path.
    The only intervention is a physical gather after ``prune_layer``.
    """

    llm = model.PaliGemma.llm
    module = llm.module
    variables = _linen_variables(llm)
    scanned_params = variables["params"]["layers"]
    depth = int(module.configs[0].depth)
    if not 0 <= int(prune_layer) < depth:
        raise ValueError(f"prune_layer={prune_layer} outside [0, {depth})")

    visual_indices_np = np.asarray(visual_indices, dtype=np.int32)
    visual_keep_mask = np.asarray(visual_keep_mask, dtype=bool).reshape(-1)
    if visual_indices_np.size != visual_keep_mask.size:
        raise ValueError("visual keep mask does not match visual prefix indices")
    keep_all = np.ones(int(prefix_tokens.shape[1]), dtype=bool)
    keep_all[visual_indices_np] = visual_keep_mask
    keep_idx = jnp.asarray(np.flatnonzero(keep_all), dtype=jnp.int32)

    # RoPE coordinates come from the unpruned official prefix and are gathered
    # after deletion.  This preserves positions instead of compact-reindexing.
    full_positions = jnp.cumsum(prefix_mask, axis=1) - 1
    positions = full_positions
    current_mask = prefix_mask
    current_ar_mask = prefix_ar_mask
    x = prefix_tokens
    # Preserve the official scan/remat execution before and after the gather.
    # Segment A contains layer K, so its KV memory is generated from the full
    # prefix and then sliced to the final token order.  Segment B then runs on
    # the physically shortened sequence with *gathered original* RoPE coords.
    split = int(prune_layer) + 1
    early_params = _slice_scan_params(scanned_params, 0, split, depth)
    early_blocks = _official_scanned_blocks(module, split)
    early_outputs, early_cache = early_blocks.apply(
        {"params": early_params},
        [x, None],
        None,
        positions,
        make_attn_mask(current_mask, current_ar_mask)[:, None, :, :],
        [None, None],
        True,
    )
    x = jnp.take(early_outputs[0], keep_idx, axis=1)
    current_mask = jnp.take(current_mask, keep_idx, axis=1)
    # Prefix autoregressive layout is a shared one-dimensional [T] vector.
    current_ar_mask = jnp.take(current_ar_mask, keep_idx, axis=0)
    positions = jnp.take(full_positions, keep_idx, axis=1)
    early_k = jnp.take(early_cache[0], keep_idx, axis=2)
    early_v = jnp.take(early_cache[1], keep_idx, axis=2)

    # ``nn.scan`` parameter slices are materialized arrays.  On a 24 GB GPU,
    # retaining the early segment while constructing the late one can double
    # the transient parameter residency.  The gathered activations/KV are the
    # only values needed past this point, so release that segment before
    # building the post-pruning scan.  This is a memory-lifetime change only.
    del early_outputs, early_cache, early_blocks, early_params

    if split < depth:
        late_params = _slice_scan_params(scanned_params, split, depth, depth)
        late_blocks = _official_scanned_blocks(module, depth - split)
        late_outputs, late_cache = late_blocks.apply(
            {"params": late_params},
            [x, None],
            None,
            positions,
            make_attn_mask(current_mask, current_ar_mask)[:, None, :, :],
            [None, None],
            True,
        )
        x = late_outputs[0]
        cache_k = jnp.concatenate([early_k, late_cache[0]], axis=0)
        cache_v = jnp.concatenate([early_v, late_cache[1]], axis=0)
        del late_outputs, late_cache, late_blocks, late_params
    else:
        cache_k, cache_v = early_k, early_v
    final_norm = gemma.RMSNorm(name="final_norm")
    x, _ = final_norm.apply({"params": variables["params"]["final_norm"]}, x, None)
    return OfficialLayerPruneResult(
        prefix_output=x,
        kv_cache=(cache_k, cache_v),
        prefix_mask=current_mask,
        prefix_ar_mask=current_ar_mask,
        keep_idx=keep_idx,
        pruned_layer=int(prune_layer),
    )


def unrolled_official_prefix_prune_keep_idx(
    model,
    prefix_tokens,
    prefix_mask,
    prefix_ar_mask,
    keep_idx,
    *,
    prune_layer: int,
) -> OfficialLayerPruneResult:
    """JAX-friendly variant of ``unrolled_official_prefix_prune``.

    ``keep_idx`` is already the full-prefix index list to retain.  This avoids
    host NumPy mask construction inside a jitted online policy path while
    preserving the exact two-segment official Gemma execution.
    """

    llm = model.PaliGemma.llm
    module = llm.module
    variables = _linen_variables(llm)
    scanned_params = variables["params"]["layers"]
    depth = int(module.configs[0].depth)
    if not 0 <= int(prune_layer) < depth:
        raise ValueError(f"prune_layer={prune_layer} outside [0, {depth})")
    keep_idx = jnp.asarray(keep_idx, dtype=jnp.int32)

    full_positions = jnp.cumsum(prefix_mask, axis=1) - 1
    positions = full_positions
    current_mask = prefix_mask
    current_ar_mask = prefix_ar_mask
    x = prefix_tokens
    split = int(prune_layer) + 1
    early_params = _slice_scan_params(scanned_params, 0, split, depth)
    early_blocks = _official_scanned_blocks(module, split)
    early_outputs, early_cache = early_blocks.apply(
        {"params": early_params},
        [x, None],
        None,
        positions,
        make_attn_mask(current_mask, current_ar_mask)[:, None, :, :],
        [None, None],
        True,
    )
    x = jnp.take(early_outputs[0], keep_idx, axis=1)
    current_mask = jnp.take(current_mask, keep_idx, axis=1)
    current_ar_mask = jnp.take(current_ar_mask, keep_idx, axis=0)
    positions = jnp.take(full_positions, keep_idx, axis=1)
    early_k = jnp.take(early_cache[0], keep_idx, axis=2)
    early_v = jnp.take(early_cache[1], keep_idx, axis=2)
    del early_outputs, early_cache, early_blocks, early_params

    if split < depth:
        late_params = _slice_scan_params(scanned_params, split, depth, depth)
        late_blocks = _official_scanned_blocks(module, depth - split)
        late_outputs, late_cache = late_blocks.apply(
            {"params": late_params},
            [x, None],
            None,
            positions,
            make_attn_mask(current_mask, current_ar_mask)[:, None, :, :],
            [None, None],
            True,
        )
        x = late_outputs[0]
        cache_k = jnp.concatenate([early_k, late_cache[0]], axis=0)
        cache_v = jnp.concatenate([early_v, late_cache[1]], axis=0)
        del late_outputs, late_cache, late_blocks, late_params
    else:
        cache_k, cache_v = early_k, early_v
    final_norm = gemma.RMSNorm(name="final_norm")
    x, _ = final_norm.apply({"params": variables["params"]["final_norm"]}, x, None)
    return OfficialLayerPruneResult(
        prefix_output=x,
        kv_cache=(cache_k, cache_v),
        prefix_mask=current_mask,
        prefix_ar_mask=current_ar_mask,
        keep_idx=keep_idx,
        pruned_layer=int(prune_layer),
    )


def _rms_norm(x, scale, eps: float = 1e-6):
    dtype = x.dtype
    var = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
    y = x * jax.lax.rsqrt(var + eps)
    return (y * (1.0 + scale)).astype(dtype)


def _apply_rope(x, positions, max_wavelength=10_000):
    freq_exponents = (2.0 / x.shape[-1]) * jnp.arange(x.shape[-1] // 2, dtype=jnp.float32)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None] / timescale[None, None, :]
    radians = radians[..., None, :]
    sin, cos = jnp.sin(radians), jnp.cos(radians)
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(x.dtype)


def _einsum_qkv(x, p, *, num_heads: int, num_kv_heads: int):
    if "qkv_einsum" in p:
        return jnp.einsum("bsd,zkdh->zbskh", x, p["qkv_einsum"]["w"])
    q = jnp.einsum("btd,ndh->btnh", x, p["q_einsum"]["w"])
    kv = jnp.einsum("bsd,zkdh->zbskh", x, p["kv_einsum"]["w"])
    return q, kv[0], kv[1]


def _attn_vec(y, p):
    return jnp.einsum("btnh,nhd->btd", y, p["attn_vec_einsum"]["w"])


def _mlp(x, p):
    # OpenPI's LoRA FeedForward stores non-LoRA weights under gating_einsum and linear.
    gate_w = p["mlp"]["gating_einsum"]
    lin_w = p["mlp"]["linear"]
    if isinstance(gate_w, dict):
        gate_w = gate_w.get("w", gate_w.get("kernel", gate_w))
    if isinstance(lin_w, dict):
        lin_w = lin_w.get("w", lin_w.get("kernel", lin_w))
    ff_gate = jnp.dot(x, gate_w[0])
    ff1 = jnp.dot(x, gate_w[1])
    return jnp.dot(jax.nn.gelu(ff_gate) * ff1, lin_w)


def _block_first_expert(x, params, positions, mask, *, num_heads: int, num_kv_heads: int, head_dim: int):
    """Run one Gemma block for the first/PaliGemma expert only."""
    p = params
    attn_p = p["attn"]
    norm_scale = p["pre_attention_norm"]["scale"]
    h = _rms_norm(x, norm_scale)
    q, k, v = _einsum_qkv(h, attn_p, num_heads=num_heads, num_kv_heads=num_kv_heads)
    q = _apply_rope(q, positions) * (head_dim ** -0.5)
    k = _apply_rope(k, positions)
    q = einops.rearrange(q, "b t (k g) h -> b t k g h", k=num_kv_heads)
    logits = jnp.einsum("btkgh,bskh->bkgts", q, k, preferred_element_type=jnp.float32)
    big_neg = -2.3819763e38
    probs = jax.nn.softmax(jnp.where(mask[:, :, None, :, :], logits, big_neg), axis=-1).astype(x.dtype)
    encoded = jnp.einsum("bkgts,bskh->btkgh", probs, v)
    encoded = einops.rearrange(encoded, "b t k g h -> b t (k g) h")
    x = x + _attn_vec(encoded, attn_p)
    h = _rms_norm(x, p["pre_ffw_norm"]["scale"])
    x = x + _mlp(h, p)
    return x, (k, v)


def _default_positions_and_mask(input_mask):
    positions = jnp.cumsum(input_mask, axis=1) - 1
    mask = input_mask[:, None, :] * input_mask[:, :, None]
    return positions, mask[:, None, :, :]


def unrolled_prefix_prune_forward_first_expert(
    scanned_layers_params: Any,
    x,
    input_mask,
    visual_keep_mask: np.ndarray,
    visual_indices: list[int],
    *,
    prune_layer: int,
    num_heads: int = 8,
    num_kv_heads: int = 1,
    head_dim: int = 256,
) -> UnrolledPruneResult:
    """Run prefix layers and physically shorten tokens after ``prune_layer``.

    This function is the shape-reducing primitive needed by FastV/VLA-Pruner
    latency experiments.  It handles the first/PaliGemma expert prefix path,
    which is the path used to build the PI0.5 prefix memory.
    """
    visual_indices_np = np.asarray(visual_indices, dtype=np.int32)
    visual_keep_mask = np.asarray(visual_keep_mask, dtype=bool)
    keep_all = np.ones(int(x.shape[1]), dtype=bool)
    keep_all[visual_indices_np] = visual_keep_mask
    keep_idx = jnp.asarray(np.nonzero(keep_all)[0].astype(np.int32))

    depth = int(next(iter(jax.tree.leaves(scanned_layers_params))).shape[0])
    kv_layers_k, kv_layers_v = [], []
    pruned = False
    for layer_idx in range(depth):
        positions, mask = _default_positions_and_mask(input_mask)
        layer_params = _tree_layer(scanned_layers_params, layer_idx)
        x, (k, v) = _block_first_expert(
            x,
            layer_params,
            positions,
            mask,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
        if layer_idx == int(prune_layer) and not pruned:
            x = x[:, keep_idx, :]
            input_mask = input_mask[:, keep_idx]
            pruned = True
        # Store post-prune aligned cache for suffix decoding; earlier layers are
        # sliced to the final kept prefix for consistent stack shape.
        kk = k[:, keep_idx, :, :] if k.shape[1] != len(keep_idx) else k
        vv = v[:, keep_idx, :, :] if v.shape[1] != len(keep_idx) else v
        kv_layers_k.append(kk)
        kv_layers_v.append(vv)
    return UnrolledPruneResult(
        xs=[x, None],
        kv_cache=(jnp.stack(kv_layers_k, axis=0), jnp.stack(kv_layers_v, axis=0)),
        keep_idx=keep_idx,
        pruned_layer=int(prune_layer),
    )


def synthetic_scanned_layers_params(
    depth: int = 4,
    width: int = 64,
    mlp_dim: int = 128,
    num_heads: int = 8,
    num_kv_heads: int = 1,
    head_dim: int = 16,
):
    """Small deterministic params for closed-loop shape tests."""
    rng = np.random.default_rng(0)
    def arr(shape, scale=0.02):
        return jnp.asarray(rng.normal(0, scale, size=shape).astype("float32"))

    return {
        "pre_attention_norm": {"scale": jnp.zeros((depth, width), dtype=jnp.float32)},
        "attn": {
            "q_einsum": {"w": arr((depth, num_heads, width, head_dim))},
            "kv_einsum": {"w": arr((depth, 2, num_kv_heads, width, head_dim))},
            "attn_vec_einsum": {"w": arr((depth, num_heads, head_dim, width))},
        },
        "pre_ffw_norm": {"scale": jnp.zeros((depth, width), dtype=jnp.float32)},
        "mlp": {
            "gating_einsum": arr((depth, 2, width, mlp_dim)),
            "linear": arr((depth, mlp_dim, width)),
        },
    }
