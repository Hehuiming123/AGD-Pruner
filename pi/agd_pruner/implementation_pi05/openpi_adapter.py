#!/usr/bin/env python3
"""OpenPI PI0.5 prefix-token pruning adapter.

The adapter mirrors ``Pi0.sample_actions`` but exposes the prefix-token stage
where our V1/V3Mix selectors operate.  It is intentionally separate from the
official OpenPI source tree so the baseline policy remains inspectable.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import einops
import jax
import jax.numpy as jnp
import numpy as np
from flax.nnx.bridge import variables as bridge_variables

from code_for_analysis.pi05_pruning.schema import SelectorConfig, TokenSpans
from code_for_analysis.pi05_pruning.layer_kv_adapters import (
    compress_gemma_kv_cache,
    kv_cache_metadata,
    kv_keep_indices,
    make_layer_pruning_plan,
)
from code_for_analysis.pi05_pruning.schema import Method, PruningPosition
from code_for_analysis.pi05_pruning.token_selectors import Pi05Selector, SelectorInputs
from code_for_analysis.pi05_pruning.unrolled_gemma import (
    unrolled_official_prefix_prune,
    unrolled_official_prefix_prune_keep_idx,
)


@dataclass
class PrefixBundle:
    tokens: Any
    mask: Any
    ar_mask: Any
    spans: TokenSpans
    visual_valid_mask: Any


def _linen_variables(llm):
    attrs = {name: getattr(llm, name) for name in llm.linen_attributes}
    return bridge_variables.nnx_attrs_to_linen_vars(attrs)


def _find_attention_probs(tree):
    if isinstance(tree, Mapping):
        if "attention_probs" in tree:
            return tree["attention_probs"]
        for value in tree.values():
            found = _find_attention_probs(value)
            if found is not None:
                return found
    if isinstance(tree, (tuple, list)):
        for value in tree:
            found = _find_attention_probs(value)
            if found is not None:
                return found
    return None


def genuine_action_attention_scores(model, observation, bundle: PrefixBundle, noise, *, layer_index: int) -> np.ndarray:
    """Return real action-query attention at one Gemma layer for FastV.

    The diagnostic collection is emitted by the official PI0.5 attention
    module.  This deliberately avoids feature-norm or cosine proxies.
    """
    visual_indices = np.asarray(bundle.spans.visual_indices, dtype=np.int64)
    valid = np.asarray(jax.device_get(bundle.visual_valid_mask[0]), dtype=bool)
    time_value = jnp.full((observation.state.shape[0],), 0.5, dtype=jnp.float32)
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(observation, noise, time_value)
    input_mask = jnp.concatenate([bundle.mask, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([bundle.ar_mask, suffix_ar_mask], axis=0)
    positions = jnp.cumsum(input_mask, axis=1) - 1
    variables = _linen_variables(model.PaliGemma.llm)
    (_, mutable) = model.PaliGemma.llm.module.apply(
        variables,
        [bundle.tokens, suffix_tokens],
        positions=positions,
        mask=make_attn_mask(input_mask, ar_mask),
        adarms_cond=[None, adarms_cond],
        mutable=["intermediates"],
    )
    probs = _find_attention_probs(mutable)
    if probs is None:
        raise RuntimeError("PI0.5 attention hook unavailable; FastV refuses proxy scores.")
    values = np.asarray(jax.device_get(probs), dtype=np.float32)
    if values.ndim < 3:
        raise RuntimeError(f"unexpected PI0.5 attention shape {values.shape}")
    # nn.scan contributes a leading layer axis.  FastV uses its configured
    # shallow layer and the final action token as its visual-token query.
    values = values[max(0, min(int(layer_index), values.shape[0] - 1))]
    # PI0 has one state token before its action chunk while PI0.5 does not.
    # Use the actual suffix layout rather than assuming a fixed offset.
    query_index = int(bundle.spans.prefix_len + suffix_tokens.shape[1] - 1)
    selected = values[..., query_index, :][..., visual_indices]
    scores = np.asarray(selected.mean(axis=tuple(range(selected.ndim - 1))), dtype=np.float32)
    scores[~valid] = -np.inf
    return scores


def genuine_fastv_prefill_scores(model, bundle: PrefixBundle, *, layer_index: int) -> np.ndarray:
    """FastV's shallow-prefill, last-token attention score.

    This mirrors the OpenVLA-OFT FastV ``last_token`` path: score once from a
    shallow language-model prefill, then physically delete selected visual
    tokens for the actual policy rollout.  It intentionally does not run an
    additional Flow-Matching suffix diagnostic at every robot control step.
    """
    if bundle.spans.language_span is None:
        raise RuntimeError("FastV needs a language token for its last-token query.")
    visual_indices = np.asarray(bundle.spans.visual_indices, dtype=np.int64)
    valid = np.asarray(jax.device_get(bundle.visual_valid_mask[0]), dtype=bool)
    positions = jnp.cumsum(bundle.mask, axis=1) - 1
    variables = _linen_variables(model.PaliGemma.llm)
    (_, mutable) = model.PaliGemma.llm.module.apply(
        variables,
        [bundle.tokens, None],
        positions=positions,
        mask=make_attn_mask(bundle.mask, bundle.ar_mask),
        mutable=["intermediates"],
    )
    probs = _find_attention_probs(mutable)
    if probs is None:
        raise RuntimeError("PI0.5 attention hook unavailable; FastV refuses proxy scores.")
    values = np.asarray(jax.device_get(probs), dtype=np.float32)
    if values.ndim < 3:
        raise RuntimeError(f"unexpected PI0.5 attention shape {values.shape}")
    values = values[max(0, min(int(layer_index), values.shape[0] - 1))]
    query_index = int(bundle.spans.language_span[1] - 1)
    selected = values[..., query_index, :][..., visual_indices]
    scores = np.asarray(selected.mean(axis=tuple(range(selected.ndim - 1))), dtype=np.float32)
    scores[~valid] = -np.inf
    return scores


def genuine_text_attention_scores(model, bundle: PrefixBundle, *, layer_index: int = -1) -> np.ndarray:
    """Return genuine instruction-query attention to visual prefix tokens.

    This is an eager diagnostic prefill used only for an attention baseline's
    selector.  The rollout itself still uses the shorter compiled prefix and
    KV cache, so this cost is recorded as selector overhead rather than hidden
    inside model latency.
    """
    if bundle.spans.language_span is None:
        raise RuntimeError("Text attention requires a language span.")
    visual_indices = np.asarray(bundle.spans.visual_indices, dtype=np.int64)
    valid = np.asarray(jax.device_get(bundle.visual_valid_mask[0]), dtype=bool)
    variables = _linen_variables(model.PaliGemma.llm)
    positions = jnp.cumsum(bundle.mask, axis=1) - 1
    (_, mutable) = model.PaliGemma.llm.module.apply(
        variables,
        [bundle.tokens, None],
        positions=positions,
        mask=make_attn_mask(bundle.mask, bundle.ar_mask),
        mutable=["intermediates"],
    )
    probs = _find_attention_probs(mutable)
    if probs is None:
        raise RuntimeError("PI attention hook unavailable; text-attention baseline refuses a proxy.")
    values = np.asarray(jax.device_get(probs), dtype=np.float32)
    if values.ndim < 3:
        raise RuntimeError(f"unexpected PI attention shape {values.shape}")
    values = values[max(-values.shape[0], min(int(layer_index), values.shape[0] - 1))]
    start, end = bundle.spans.language_span
    if end <= start:
        raise RuntimeError("Empty language span for text attention.")
    selected = values[..., start:end, :][..., visual_indices]
    scores = np.asarray(selected.mean(axis=tuple(range(selected.ndim - 1))), dtype=np.float32)
    scores[~valid] = -np.inf
    return scores


def make_attn_mask(input_mask, mask_ar):
    from openpi.models.pi0 import make_attn_mask as _make_attn_mask

    return _make_attn_mask(input_mask, mask_ar)


def embed_prefix_with_spans(model, obs) -> PrefixBundle:
    """Equivalent to Pi0.embed_prefix, plus per-view spans."""
    tokens = []
    input_mask = []
    ar_mask: list[bool] = []
    image_spans: dict[str, tuple[int, int]] = {}
    visual_valid = []
    cursor = 0
    for name in obs.images:
        image_tokens, _ = model.PaliGemma.img(obs.images[name], train=False)
        tokens.append(image_tokens)
        image_mask = einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1])
        input_mask.append(image_mask)
        visual_valid.append(image_mask)
        ar_mask += [False] * image_tokens.shape[1]
        image_spans[name] = (cursor, cursor + int(image_tokens.shape[1]))
        cursor += int(image_tokens.shape[1])
    language_span = None
    if obs.tokenized_prompt is not None:
        tokenized_inputs = model.PaliGemma.llm(obs.tokenized_prompt, method="embed")
        tokens.append(tokenized_inputs)
        input_mask.append(obs.tokenized_prompt_mask)
        ar_mask += [False] * tokenized_inputs.shape[1]
        language_span = (cursor, cursor + int(tokenized_inputs.shape[1]))
        cursor += int(tokenized_inputs.shape[1])
    return PrefixBundle(
        tokens=jnp.concatenate(tokens, axis=1),
        mask=jnp.concatenate(input_mask, axis=1),
        ar_mask=jnp.array(ar_mask),
        spans=TokenSpans(image_spans=image_spans, language_span=language_span, prefix_len=cursor),
        visual_valid_mask=jnp.concatenate(visual_valid, axis=1),
    )


def embed_prefix_with_spans_valid_images(model, obs) -> PrefixBundle:
    """Prefix embedding that physically skips invalid image slots.

    LIBERO PI0.5 observations contain three image keys, but only the global
    and wrist views are valid.  The official prefix path still runs the image
    encoder on the masked-out third slot.  For offline labels, removing an
    all-false image slot is equivalent to keeping masked tokens, and avoids a
    wasted SigLIP forward.  Valid views are stacked so the image encoder runs
    once with batch size equal to the number of active views.
    """
    tokens = []
    input_mask = []
    ar_mask: list[bool] = []
    image_spans: dict[str, tuple[int, int]] = {}
    visual_valid = []
    cursor = 0

    active = []
    for name in obs.images:
        mask = jnp.asarray(obs.image_masks[name])
        if bool(np.asarray(jax.device_get(jnp.any(mask)))):
            active.append(name)

    if active:
        stacked = jnp.concatenate([obs.images[name] for name in active], axis=0)
        stacked_tokens, _ = model.PaliGemma.img(stacked, train=False)
        view_token_len = int(stacked_tokens.shape[1])
        for view_id, name in enumerate(active):
            image_tokens = stacked_tokens[view_id : view_id + 1]
            tokens.append(image_tokens)
            image_mask = einops.repeat(obs.image_masks[name], "b -> b s", s=view_token_len)
            input_mask.append(image_mask)
            visual_valid.append(image_mask)
            ar_mask += [False] * view_token_len
            image_spans[name] = (cursor, cursor + view_token_len)
            cursor += view_token_len

    language_span = None
    if obs.tokenized_prompt is not None:
        tokenized_inputs = model.PaliGemma.llm(obs.tokenized_prompt, method="embed")
        tokens.append(tokenized_inputs)
        input_mask.append(obs.tokenized_prompt_mask)
        ar_mask += [False] * tokenized_inputs.shape[1]
        language_span = (cursor, cursor + int(tokenized_inputs.shape[1]))
        cursor += int(tokenized_inputs.shape[1])

    if not tokens:
        raise ValueError("No valid images or language tokens available for prefix embedding.")
    if visual_valid:
        visual_valid_mask = jnp.concatenate(visual_valid, axis=1)
    else:
        visual_valid_mask = jnp.zeros((obs.state.shape[0], 0), dtype=bool)
    return PrefixBundle(
        tokens=jnp.concatenate(tokens, axis=1),
        mask=jnp.concatenate(input_mask, axis=1),
        ar_mask=jnp.array(ar_mask),
        spans=TokenSpans(image_spans=image_spans, language_span=language_span, prefix_len=cursor),
        visual_valid_mask=visual_valid_mask,
    )


def _apply_prellm_visual_mask(bundle: PrefixBundle, visual_keep: np.ndarray):
    visual_indices = np.asarray(bundle.spans.visual_indices, dtype=np.int64)
    if visual_keep.size != visual_indices.size:
        raise ValueError(f"visual_keep has {visual_keep.size} tokens, expected {visual_indices.size}")
    keep_prefix = np.ones(bundle.spans.prefix_len, dtype=bool)
    keep_prefix[visual_indices] = visual_keep.astype(bool)
    keep_idx = np.nonzero(keep_prefix)[0].astype(np.int32)
    return (
        bundle.tokens[:, keep_idx, :],
        bundle.mask[:, keep_idx],
        bundle.ar_mask[keep_idx],
        keep_idx,
    )


def fixed_budget_visual_keep(
    bundle: PrefixBundle,
    visual_keep: np.ndarray,
    *,
    prune_rate: float,
    mode: str = "normal",
    wrist_weight: float = 1.35,
    fine_bonus: float = 0.10,
    coarse_discount: float = 0.10,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Canonicalize a selector mask to one fixed per-view gather shape.

    The selected *identity* still comes from each method.  This helper only
    fixes each active camera's K so XLA sees one shape for a normal/coarse/fine
    tier.  Invalid image slots (the third LIBERO placeholder) always receive
    K=0 and are physically removed before prefix prefill.
    """
    visual_keep = np.asarray(visual_keep, dtype=bool).reshape(-1)
    visual_indices = np.asarray(bundle.spans.visual_indices, dtype=np.int64)
    valid = np.asarray(jax.device_get(bundle.visual_valid_mask[0]), dtype=bool).reshape(-1)
    if visual_keep.size != visual_indices.size or valid.size != visual_indices.size:
        raise ValueError("visual selection and prefix layout have incompatible sizes")
    # Fixed-shape buckets: IGNORE prune_rate, use ONLY the mode.
    # This ensures XLA sees exactly 3 shapes (coarse/normal/fine), no recompilation.
    _BUCKET_KEEP = {"coarse": 0.20, "normal": 0.35, "fine": 0.50}
    # Use the actual prune_rate-based keep ratio for methods that pass it explicitly
    # (ours_gate_v1 etc).  Bucket key "exact" means "use 1.0 - prune_rate directly".
    if mode in {"exact", "exact_global"}:
        keep_ratio = 1.0 - float(prune_rate)
    else:
        keep_ratio = _BUCKET_KEEP.get(mode, 0.35)

    spans = list(bundle.spans.image_spans.items())
    active: list[tuple[str, np.ndarray]] = []
    for name, (start, end) in spans:
        local = np.arange(start, end, dtype=np.int64)
        local = local[valid[local]]
        if local.size:
            active.append((name, local))
    target = int(round(int(valid.sum()) * keep_ratio))
    target = max(len(active), min(int(valid.sum()), target)) if active else 0

    if mode == "exact_global":
        out = np.zeros_like(visual_keep)
        candidate = np.asarray(visual_keep & valid, dtype=bool)
        chosen = np.flatnonzero(candidate)
        if chosen.size < target:
            fill = np.flatnonzero(valid & ~candidate)
            chosen = np.concatenate([chosen, fill])[:target]
        elif chosen.size > target:
            chosen = chosen[:target]
        out[chosen] = True
        per_view: dict[str, int] = {}
        for name, (start, end) in spans:
            per_view[name] = int(out[start:end].sum())
        if int(out.sum()) != target:
            raise RuntimeError(f"global fixed budget produced {out.sum()} tokens, expected {target}")
        return out, {
            "budget_mode": mode,
            "fixed_visual_keep_ratio": float(keep_ratio),
            "valid_visual_tokens": int(valid.sum()),
            "fixed_visual_tokens_kept": int(out.sum()),
            "per_view_kept": per_view,
            "invalid_visual_tokens_removed": int((~valid).sum()),
        }

    weights = np.asarray([float(idx.size) * (float(wrist_weight) if "wrist" in name.lower() else 1.0) for name, idx in active])
    raw = target * weights / max(float(weights.sum()), 1e-8)
    budgets = np.floor(raw).astype(np.int64)
    budgets = np.maximum(budgets, 1)
    capacities = np.asarray([idx.size for _, idx in active], dtype=np.int64)
    budgets = np.minimum(budgets, capacities)
    while int(budgets.sum()) < target:
        choices = np.where(budgets < capacities)[0]
        if not choices.size:
            break
        pick = choices[np.argmax(raw[choices] - budgets[choices])]
        budgets[pick] += 1
    while int(budgets.sum()) > target:
        choices = np.where(budgets > 1)[0]
        if not choices.size:
            break
        pick = choices[np.argmin(raw[choices] - budgets[choices])]
        budgets[pick] -= 1

    out = np.zeros_like(visual_keep)
    per_view: dict[str, int] = {}
    # Existing selected tokens are ranked first; stable index order only breaks
    # ties when a method did not provide a dense score for a view.
    for (name, idx), budget in zip(active, budgets, strict=True):
        chosen_first = idx[visual_keep[idx]]
        remainder = idx[~visual_keep[idx]]
        chosen = np.concatenate([chosen_first, remainder])[: int(budget)]
        out[chosen] = True
        per_view[name] = int(chosen.size)
    if int(out.sum()) != target:
        raise RuntimeError(f"fixed budget produced {out.sum()} tokens, expected {target}")
    return out, {
        "budget_mode": mode,
        "fixed_visual_keep_ratio": float(keep_ratio),
        "valid_visual_tokens": int(valid.sum()),
        "fixed_visual_tokens_kept": int(out.sum()),
        "per_view_kept": per_view,
        "invalid_visual_tokens_removed": int((~valid).sum()),
    }


def _selector_inputs_from_prefix(bundle: PrefixBundle, observation, frame_index: int = 0) -> SelectorInputs:
    visual_idx = np.asarray(bundle.spans.visual_indices, dtype=np.int64)
    view_lengths = [end - start for start, end in bundle.spans.image_spans.values()]
    token_features = np.asarray(jax.device_get(bundle.tokens[0, visual_idx, :]), dtype=np.float32)
    valid = np.asarray(jax.device_get(bundle.visual_valid_mask[0]), dtype=bool)
    instr = None
    semantic_scores = None
    if bundle.spans.language_span is not None:
        start, end = bundle.spans.language_span
        lang = np.asarray(jax.device_get(bundle.tokens[0, start:end, :]), dtype=np.float32)
        instr = lang.mean(axis=0)
        # Use the same token--instruction cosine signal as the feature-cache
        # RiskHead rows.  This makes the online semantic anchor and semantic
        # risk feature meaningful instead of silently falling back to None.
        token_norm = np.linalg.norm(token_features, axis=-1)
        instr_norm = max(float(np.linalg.norm(instr)), 1e-8)
        semantic_scores = (token_features @ instr) / np.maximum(token_norm * instr_norm, 1e-8)
    state = np.asarray(jax.device_get(observation.state[0]), dtype=np.float32)
    images = tuple(np.asarray(jax.device_get(image), dtype=np.float32) for image in observation.images.values())
    return SelectorInputs(
        token_features=token_features,
        view_lengths=view_lengths,
        valid_token_mask=valid,
        instruction_embedding=instr,
        text_attn_scores=semantic_scores,
        semantic_scores=semantic_scores,
        images=images,
        state=state,
        frame_index=frame_index,
    )


def prepare_prefix_for_pruning(model, observation):
    """Pure-JAX prefix preparation used by the compiled pruning policy path.

    Selection itself stays outside JAX because IAP/Gate/RiskHead maintain
    Python/Torch state.  Everything expensive and model-dependent is returned
    as JAX arrays so the subsequent Flow-Matching rollout can remain compiled.
    """
    from openpi.models import model as _model

    processed = _model.preprocess_observation(None, observation, train=False)
    prefix = embed_prefix_with_spans(model, processed)
    return processed, prefix.tokens, prefix.mask, prefix.ar_mask, prefix.visual_valid_mask


def prefill_pruned_prefix_kv(model, prefix_tokens, prefix_mask, prefix_ar_mask, keep_idx):
    """Gather a fixed-shape prefix and materialize its shorter Gemma KV cache."""
    keep_idx = jnp.asarray(keep_idx, dtype=jnp.int32)
    full_positions = jnp.cumsum(prefix_mask, axis=1) - 1
    pruned_tokens = jnp.take(prefix_tokens, keep_idx, axis=1)
    pruned_mask = jnp.take(prefix_mask, keep_idx, axis=1)
    pruned_ar_mask = jnp.take(prefix_ar_mask, keep_idx, axis=0)
    pruned_positions = jnp.take(full_positions, keep_idx, axis=1)
    _, kv_cache = model.PaliGemma.llm(
        [pruned_tokens, None],
        mask=make_attn_mask(pruned_mask, pruned_ar_mask),
        positions=pruned_positions,
    )
    if int(kv_cache[0].shape[2]) != int(pruned_tokens.shape[1]):
        raise RuntimeError(
            f"KV cache length {kv_cache[0].shape[2]} does not match gathered prefix {pruned_tokens.shape[1]}"
        )
    return pruned_mask, kv_cache


def denoise_step_with_pruned_kv(model, observation, full_prefix_mask, pruned_prefix_mask, kv_cache, x_t, time_value):
    """One FM denoising step whose suffix attends to the gathered prefix KV."""
    batch_size = observation.state.shape[0]
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
        observation, x_t, jnp.broadcast_to(time_value, batch_size)
    )
    suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
    cross_mask = einops.repeat(pruned_prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
    full_attn_mask = jnp.concatenate([cross_mask, suffix_attn_mask], axis=-1)
    # Retain the original valid prefix base for RoPE after physical deletion.
    positions = jnp.sum(full_prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
    prefix_out, suffix_out = model.PaliGemma.llm(
        [None, suffix_tokens],
        mask=full_attn_mask,
        positions=positions,
        kv_cache=kv_cache,
        adarms_cond=[None, adarms_cond],
    )[0]
    assert prefix_out is None
    return model.action_out_proj(suffix_out[:, -model.action_horizon :])


def sample_actions_from_prefix_tokens(
    model,
    observation,
    prefix_tokens,
    prefix_mask,
    prefix_ar_mask,
    keep_idx,
    noise,
    *,
    num_steps: int = 10,
):
    """Compiled FM rollout from already-embedded, physically pruned prefix.

    ``keep_idx`` has a fixed shape for a given pruning rate.  Thus JAX compiles
    once per prompt/prefix shape and pruning rate instead of interpreting every
    denoising step in eager mode.  RoPE coordinates remain those of the full
    valid prefix, gathered after token deletion.
    """
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    keep_idx = jnp.asarray(keep_idx, dtype=jnp.int32)
    pruned_mask, kv_cache = prefill_pruned_prefix_kv(
        model, prefix_tokens, prefix_mask, prefix_ar_mask, keep_idx
    )

    def step(carry):
        x_t, time = carry
        v_t = denoise_step_with_pruned_kv(model, observation, prefix_mask, pruned_mask, kv_cache, x_t, time)
        return x_t + dt * v_t, time + dt

    def cond(carry):
        _, time = carry
        return time >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    return x_0


def sample_actions_from_layer_pruned_prefix(
    model,
    observation,
    prefix_tokens,
    prefix_mask,
    prefix_ar_mask,
    keep_idx,
    noise,
    *,
    prune_layer: int,
    num_steps: int = 10,
):
    """Compiled FM rollout after official post-layer-K visual-token deletion."""
    dt = -1.0 / num_steps
    result = unrolled_official_prefix_prune_keep_idx(
        model,
        prefix_tokens,
        prefix_mask,
        prefix_ar_mask,
        keep_idx,
        prune_layer=int(prune_layer),
    )
    if result.kv_cache[0].shape[2] != result.prefix_mask.shape[1]:
        raise RuntimeError("Layer-pruned KV cache length does not match shortened prefix")

    def step(carry):
        x_t, time_value = carry
        v_t = denoise_step_with_pruned_kv(
            model, observation, prefix_mask, result.prefix_mask, result.kv_cache, x_t, time_value
        )
        return x_t + dt * v_t, time_value + dt

    def cond(carry):
        return carry[1] >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    return x_0, result.prefix_mask


def sample_actions_with_prellm_pruning(
    model,
    rng,
    observation,
    selector_config: SelectorConfig,
    *,
    num_steps: int = 10,
    noise=None,
    frame_index: int = 0,
    selector_device: str = "cuda",
    selector: Pi05Selector | None = None,
):
    """Sample PI0.5 actions after pruning prefix visual tokens before KV fill."""
    from openpi.models import model as _model

    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    if noise is None:
        noise = jax.random.normal(rng, (batch_size, model.action_horizon, model.action_dim))

    prefix = embed_prefix_with_spans(model, observation)
    selector = selector or Pi05Selector(selector_config, device=selector_device)
    sel_inputs = _selector_inputs_from_prefix(prefix, observation, frame_index=frame_index)
    visual_keep = selector.select_visual_mask(sel_inputs)
    visual_keep, budget_info = fixed_budget_visual_keep(
        prefix,
        visual_keep,
        prune_rate=float(selector_config.prune_rate),
        mode={"coarse" if float(selector_config.prune_rate)>=0.7 else "normal" if float(selector_config.prune_rate)>=0.5 else "fine"},
    )
    prefix_tokens, prefix_mask, prefix_ar_mask, keep_idx = _apply_prellm_visual_mask(prefix, visual_keep)

    prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
    # Preserve official full-prefix RoPE coordinates after physical deletion.
    # The masked third image slot consumes tensor indices but no RoPE position.
    full_prefix_positions = jnp.cumsum(prefix.mask, axis=1) - 1
    positions = jnp.take(full_prefix_positions, jnp.asarray(keep_idx, dtype=jnp.int32), axis=1)
    _, kv_cache = model.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)
    if int(kv_cache[0].shape[2]) != int(prefix_tokens.shape[1]):
        raise RuntimeError("PI prefix KV cache did not use the physically gathered prefix shape")

    def step(carry):
        x_t, time = carry
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
            observation, x_t, jnp.broadcast_to(time, batch_size)
        )
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        cross_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([cross_mask, suffix_attn_mask], axis=-1)
        positions = jnp.sum(prefix.mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        prefix_out, suffix_out = model.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )[0]
        assert prefix_out is None
        v_t = model.action_out_proj(suffix_out[:, -model.action_horizon :])
        return x_t + dt * v_t, time + dt

    def cond(carry):
        _, time = carry
        return time >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    return x_0, {
        "kept_prefix_indices": keep_idx,
        "visual_keep_mask": visual_keep,
        "num_visual_tokens": int(visual_keep.size),
        "num_visual_kept": int(visual_keep.sum()),
        "prefix_len_before": int(prefix.spans.prefix_len),
        "prefix_len_after": int(prefix_tokens.shape[1]),
        "kv_cache_prefix_len": int(kv_cache[0].shape[2]),
        "physical_visual_deletion": True,
        **budget_info,
        "selector": selector_config.to_json(),
    }


def sample_actions_with_kv_cache_pruning(
    model,
    rng,
    observation,
    selector_config: SelectorConfig,
    *,
    num_steps: int = 10,
    noise=None,
    frame_index: int = 0,
    selector_device: str = "cuda",
    selector: Pi05Selector | None = None,
):
    """Sample actions using true per-layer KV-cache pruning after full prefix prefill."""
    from openpi.models import model as _model

    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    if noise is None:
        noise = jax.random.normal(rng, (batch_size, model.action_horizon, model.action_dim))

    prefix = embed_prefix_with_spans(model, observation)
    selector = selector or Pi05Selector(selector_config, device=selector_device)
    sel_inputs = _selector_inputs_from_prefix(prefix, observation, frame_index=frame_index)
    if selector_config.method == Method.VLA_CACHE_KV:
        sel_inputs.action_attn_scores = None  # disabled for speed; selector uses fnorm fallback
    visual_keep = selector.select_visual_mask(sel_inputs)
    visual_keep, budget_info = fixed_budget_visual_keep(
        prefix,
        visual_keep,
        prune_rate=float(selector_config.prune_rate),
        mode={"coarse" if float(selector_config.prune_rate)>=0.7 else "normal" if float(selector_config.prune_rate)>=0.5 else "fine"},
    )

    # First run the official full-prefix prefill path.
    full_prefix_attn_mask = make_attn_mask(prefix.mask, prefix.ar_mask)
    full_positions = jnp.cumsum(prefix.mask, axis=1) - 1
    _, kv_cache = model.PaliGemma.llm([prefix.tokens, None], mask=full_prefix_attn_mask, positions=full_positions)

    keep_idx = kv_keep_indices(prefix.spans.prefix_len, prefix.spans.visual_indices, visual_keep)
    kv_cache = compress_gemma_kv_cache(kv_cache, keep_idx)
    prefix_mask = prefix.mask[:, keep_idx]
    prefix_tokens_len = int(len(keep_idx))
    if int(kv_cache[0].shape[2]) != prefix_tokens_len:
        raise RuntimeError("Compressed PI KV cache length diverged from kept-prefix indices")

    def step(carry):
        x_t, time = carry
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
            observation, x_t, jnp.broadcast_to(time, batch_size)
        )
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        cross_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([cross_mask, suffix_attn_mask], axis=-1)
        # The cache was created with full-prefix coordinates and is merely
        # compressed, so the action suffix retains the full valid-prefix base.
        positions = jnp.sum(prefix.mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        prefix_out, suffix_out = model.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )[0]
        assert prefix_out is None
        v_t = model.action_out_proj(suffix_out[:, -model.action_horizon :])
        return x_t + dt * v_t, time + dt

    def cond(carry):
        _, time = carry
        return time >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    meta = kv_cache_metadata(selector_config, visual_keep, keep_idx)
    meta["prefix_len_before_kv_prune"] = int(prefix.spans.prefix_len)
    meta["prefix_len_after_kv_prune"] = prefix_tokens_len
    # Keep the common benchmark contract used by the pre-LLM gather path.
    # Unlike that path, KV-cache pruning still performs a dense prefix prefill;
    # only the cache used by the FM suffix steps is physically shortened.
    meta["prefix_len_before"] = int(prefix.spans.prefix_len)
    meta["prefix_len_after"] = prefix_tokens_len
    meta["kv_cache_prefix_len"] = int(kv_cache[0].shape[2])
    meta["physical_visual_deletion"] = True
    meta["selector_overhead_includes_full_prefix_attention"] = bool(selector_config.method == Method.VLA_CACHE_KV)
    meta.update(budget_info)
    return x_0, meta


def sample_actions_with_layer_pruning(
    model,
    rng,
    observation,
    selector_config: SelectorConfig,
    *,
    num_steps: int = 10,
    noise=None,
    frame_index: int = 0,
    selector_device: str = "cuda",
):
    """Run a real post-layer-K gather using the numerically verified unrolled Gemma path."""
    if selector_config.method == Method.SPECPRUNE_VLA:
        raise NotImplementedError(
            "SpecPrune-VLA remains fail-closed: its paper selector requires global/local/dynamic "
            "attention and image-history rules that are not yet fully implemented."
        )
    if selector_config.method not in {Method.FASTV_LAYER, Method.VLA_PRUNER_LAYER}:
        raise ValueError(f"{selector_config.method.value} is not a supported true layer-pruning method")
    from openpi.models import model as _model

    observation = _model.preprocess_observation(None, observation, train=False)
    batch_size = observation.state.shape[0]
    if noise is None:
        noise = jax.random.normal(rng, (batch_size, model.action_horizon, model.action_dim))
    prefix = embed_prefix_with_spans(model, observation)
    selector = Pi05Selector(selector_config, device=selector_device)
    sel_inputs = _selector_inputs_from_prefix(prefix, observation, frame_index=frame_index)
    plan = make_layer_pruning_plan(selector_config, depth=int(model.PaliGemma.llm.module.configs[0].depth))
    if selector_config.method == Method.FASTV_LAYER:
        sel_inputs.action_attn_scores = genuine_fastv_prefill_scores(model, prefix, layer_index=plan.prune_layer)
    else:
        # VLA-Pruner's clean layer path follows the official FastV-style
        # trigger-layer attention signal, then fuses it with semantic and
        # temporal history inside the selector.  Do not fall back to feature
        # norm proxies for this method.
        sel_inputs.action_attn_scores = genuine_fastv_prefill_scores(model, prefix, layer_index=plan.prune_layer)
    visual_keep = selector.select_visual_mask(sel_inputs)
    visual_keep, budget_info = fixed_budget_visual_keep(
        prefix,
        visual_keep,
        prune_rate=float(selector_config.prune_rate),
        mode="exact_global",
    )
    result = unrolled_official_prefix_prune(
        model,
        prefix.tokens,
        prefix.mask,
        prefix.ar_mask,
        prefix.spans.visual_indices,
        visual_keep,
        prune_layer=plan.prune_layer,
    )
    if int(result.kv_cache[0].shape[2]) != int(result.prefix_mask.shape[1]):
        raise RuntimeError("Unrolled layer pruning produced a KV cache with the wrong shortened length")
    dt = -1.0 / num_steps

    def step(carry):
        x_t, time_value = carry
        v_t = denoise_step_with_pruned_kv(
            model, observation, prefix.mask, result.prefix_mask, result.kv_cache, x_t, time_value
        )
        return x_t + dt * v_t, time_value + dt

    def cond(carry):
        return carry[1] >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    return x_0, {
        "method": selector_config.method.value,
        "position": selector_config.resolved_position().value,
        "physical_visual_deletion": True,
        "execution": "official_unrolled_gemma_post_layer_gather",
        "num_visual_tokens": int(visual_keep.size),
        "num_visual_kept": int(visual_keep.sum()),
        "prefix_len_before": int(prefix.spans.prefix_len),
        "prefix_len_after": int(result.prefix_mask.shape[1]),
        "kv_cache_prefix_len": int(result.kv_cache[0].shape[2]),
        "prune_layer": int(plan.prune_layer),
        "layer_plan": plan.to_json(),
        "selector": selector_config.to_json(),
        **budget_info,
    }


def sample_actions_with_pruning(
    model,
    rng,
    observation,
    selector_config: SelectorConfig,
    *,
    num_steps: int = 10,
    noise=None,
    frame_index: int = 0,
    selector_device: str = "cuda",
    selector: Pi05Selector | None = None,
):
    """Dispatch PI0.5 pruning by declared pruning position."""
    method = selector_config.method
    pos = selector_config.resolved_position()
    if method == Method.FULL or selector_config.prune_rate <= 0:
        return model.sample_actions(rng, observation, num_steps=num_steps, noise=noise), {
            "method": method.value,
            "position": "full",
            "prune_rate": 0.0,
        }
    if pos == PruningPosition.PRE_LLM:
        return sample_actions_with_prellm_pruning(
            model,
            rng,
            observation,
            selector_config,
            num_steps=num_steps,
            noise=noise,
            frame_index=frame_index,
            selector_device=selector_device,
            selector=selector,
        )
    if pos == PruningPosition.KV_CACHE:
        return sample_actions_with_kv_cache_pruning(
            model,
            rng,
            observation,
            selector_config,
            num_steps=num_steps,
            noise=noise,
            frame_index=frame_index,
            selector_device=selector_device,
            selector=selector,
        )
    if pos == PruningPosition.LAYER:
        return sample_actions_with_layer_pruning(
            model,
            rng,
            observation,
            selector_config,
            num_steps=num_steps,
            noise=noise,
            frame_index=frame_index,
            selector_device=selector_device,
        )
    raise ValueError(f"Unsupported pruning position: {pos}")
