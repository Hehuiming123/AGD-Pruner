#!/usr/bin/env python3
"""PI0.5 with real token pruning inside sample_actions (NOT outer wrapper).

Inserts a token-gather step after embed_prefix, before the prefix KV cache
is computed. Uses fixed-shape token buckets to avoid XLA recompilation.
The shorter KV cache is reused across all 10 denoising steps.

Fixed buckets (coarse/normal/fine) per view:
  - coarse:  28% visual keep (prune90)
  - normal:  35% visual keep (prune70)
  - fine:    45% visual keep (prune50)
"""

import logging
import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at

from openpi.models.pi0 import Pi0, make_attn_mask

log = logging.getLogger(__name__)

# ── Fixed bucket keep ratios ──
BUCKET_RATIOS = {
    "coarse": 0.28,
    "normal": 0.35,
    "fine": 0.45,
}


def compute_visual_importance(
    visual_tokens: at.Float[at.Array, "b v_emb"],
    instr_embed: at.Float[at.Array, "b i_emb"] | None,
) -> at.Float[at.Array, "b v"]:
    """FlashAttention-safe: token feature L2 norm + optional instruction cosine."""
    # Feature norm (dominant signal)
    fnorm = jnp.linalg.norm(visual_tokens, axis=-1)  # [b, v]

    if instr_embed is not None and instr_embed.shape[-1] == visual_tokens.shape[-1]:
        # Instruction cosine as auxiliary
        instr = instr_embed[:, 0, :] if instr_embed.ndim == 3 else instr_embed
        token_norm = jnp.linalg.norm(visual_tokens, axis=-1) + 1e-8
        instr_norm = jnp.linalg.norm(instr, axis=-1, keepdims=True) + 1e-8
        cosine = jnp.einsum("bve,be->bv", visual_tokens, instr) / (token_norm * instr_norm.squeeze(-1))
        cosine = (cosine + 1.0) / 2.0  # normalize to [0, 1]
        fnorm = (fnorm - fnorm.min(axis=-1, keepdims=True)) / (
            fnorm.max(axis=-1, keepdims=True) - fnorm.min(axis=-1, keepdims=True) + 1e-8
        )
        return 0.5 * fnorm + 0.5 * cosine
    return fnorm


def prune_prefix_tokens(
    prefix_tokens: at.Float[at.Array, "b s e"],
    prefix_mask: at.Bool[at.Array, "b s"],
    prefix_ar_mask: at.Bool[at.Array, " s"],
    visual_token_counts: list[int],
    bucket: str = "normal",
) -> tuple[
    at.Float[at.Array, "b s2 e"],
    at.Bool[at.Array, "b s2"],
    at.Bool[at.Array, " s2"],
]:
    """Gather visual tokens in prefix, keeping ALL non-visual tokens.

    Args:
        prefix_tokens: [batch, seq_len, emb_dim] — from embed_prefix
        prefix_mask: [batch, seq_len] — True where token is valid
        prefix_ar_mask: [seq_len] — True where token can only attend to self+left
        visual_token_counts: list[int] — number of visual tokens per image/view
        bucket: "coarse" | "normal" | "fine"

    Returns:
        pruned tokens, mask, ar_mask with reduced sequence length
    """
    keep_ratio = BUCKET_RATIOS.get(bucket, 0.35)
    total_vis = sum(visual_token_counts)
    total_tokens = prefix_tokens.shape[1]
    non_vis_count = total_tokens - total_vis

    # All non-visual tokens are always kept
    non_vis_indices = jnp.arange(non_vis_count, total_tokens) if non_vis_count > 0 else jnp.array([], dtype=jnp.int32)

    # Per-view: keep top-k visual tokens by feature norm
    offset = 0
    kept_vis = []
    for vn in visual_token_counts:
        if vn == 0:
            continue
        vis_slice = jnp.arange(offset, offset + vn)
        vis_tok = prefix_tokens[:, offset : offset + vn, :]
        scores = jnp.linalg.norm(vis_tok, axis=-1)  # [b, vn]
        k = max(1, int(vn * keep_ratio))
        # Top-k per batch item (batched top-k)
        top_k = jax.lax.top_k(scores, k)[1]  # [b, k] indices within the view
        top_k_global = top_k + offset  # map to global indices
        kept_vis.append(top_k_global)
        offset += vn

    if kept_vis:
        kept_vis = jnp.sort(jnp.concatenate(kept_vis, axis=-1), axis=-1)
    else:
        kept_vis = jnp.zeros((prefix_tokens.shape[0], 0), dtype=jnp.int32)

    # Combine: non-visual + kept visual
    non_vis_global = jnp.tile(jnp.arange(total_vis, total_tokens)[None, :], (prefix_tokens.shape[0], 1))
    keep_indices = jnp.concatenate([kept_vis, non_vis_global], axis=-1)
    keep_indices = jnp.sort(keep_indices, axis=-1)

    # Gather
    pruned_tokens = jnp.take_along_axis(prefix_tokens, keep_indices[..., None], axis=1)
    pruned_mask = jnp.take_along_axis(prefix_mask, keep_indices, axis=1)
    pruned_ar_mask = prefix_ar_mask[keep_indices[0]]  # ar_mask is shared across batch

    return pruned_tokens, pruned_mask, pruned_ar_mask


class Pi0Pruned(Pi0):
    """PI0.5 with token pruning inside sample_actions."""

    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs, bucket: str = "normal"):
        super().__init__(config, rngs)
        self._prune_bucket = bucket

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        prune_bucket: str | None = None,
    ) -> _model.Actions:
        bucket = prune_bucket or self._prune_bucket
        observation = _model.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        # ── embed prefix ──
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)

        # ── PRUNE visual tokens ──
        if bucket in BUCKET_RATIOS:
            # Count visual tokens per image
            visual_token_counts = []
            for name in observation.images:
                img_tokens, _ = self.PaliGemma.img(observation.images[name], train=False)
                visual_token_counts.append(img_tokens.shape[1])

            prefix_tokens, prefix_mask, prefix_ar_mask = prune_prefix_tokens(
                prefix_tokens, prefix_mask, prefix_ar_mask,
                visual_token_counts, bucket,
            )
            log.debug(
                "Pruned prefix: %s bucket, %d vis tokens -> %d total",
                bucket, sum(visual_token_counts), prefix_tokens.shape[1],
            )

        # ── prefix KV cache with pruned tokens ──
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        # ── Denoising loop (same as original, but with pruned prefix_mask) ──
        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask_for_suffix = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn_mask_for_suffix, suffix_attn_mask], axis=-1)
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0
