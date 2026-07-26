#!/usr/bin/env python3
"""OpenPI policy wrapper that dispatches PI0.5 pruning methods."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from openpi.models import model as _model
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config

from code_for_analysis.pi05_pruning.openpi_adapter import (
    PrefixBundle,
    _find_attention_probs,
    _linen_variables,
    _selector_inputs_from_prefix,
    fixed_budget_visual_keep,
    genuine_action_attention_scores,
    genuine_fastv_prefill_scores,
    genuine_text_attention_scores,
    make_attn_mask,
    prepare_prefix_for_pruning,
    sample_actions_from_layer_pruned_prefix,
    sample_actions_from_prefix_tokens,
    sample_actions_with_pruning,
)
from code_for_analysis.pi05_pruning.layer_kv_adapters import make_layer_pruning_plan
from code_for_analysis.pi05_pruning.schema import Method, PruningPosition, SelectorConfig, TokenSpans
from code_for_analysis.pi05_pruning.token_selectors import Pi05Selector


class Pi05PruningPolicy:
    """A lightweight equivalent of OpenPI Policy with a pruning sample path."""

    def __init__(
        self,
        base_policy,
        selector_config: SelectorConfig,
        *,
        selector_device: str = "cuda",
        num_steps: int = 10,
    ):
        if getattr(base_policy, "_is_pytorch_model", False):
            raise RuntimeError("PI0.5 JAX pruning wrapper currently expects a JAX OpenPI policy.")
        self._base = base_policy
        self._selector_config = selector_config
        self._selector_device = selector_device
        self._num_steps = int(num_steps)
        self._rng = getattr(base_policy, "_rng", jax.random.key(0))
        self._request_index = 0
        self._last_actions: np.ndarray | None = None
        self._selector = Pi05Selector(selector_config, device=selector_device)
        graphdef, state = nnx.split(base_policy._model)
        self._model_graphdef = graphdef
        self._model_state = state

        def prepare(state, observation):
            model = nnx.merge(graphdef, state)
            return prepare_prefix_for_pruning(model, observation)

        def sample(state, observation, prefix_tokens, prefix_mask, prefix_ar_mask, keep_idx, noise):
            model = nnx.merge(graphdef, state)
            return sample_actions_from_prefix_tokens(
                model,
                observation,
                prefix_tokens,
                prefix_mask,
                prefix_ar_mask,
                keep_idx,
                noise,
                num_steps=self._num_steps,
            )

        layer_plan = None
        if selector_config.method in {Method.FASTV_LAYER, Method.VLA_PRUNER_LAYER}:
            base_model = base_policy._model
            layer_plan = make_layer_pruning_plan(
                selector_config,
                depth=int(base_model.PaliGemma.llm.module.configs[0].depth),
            )
        self._layer_plan = layer_plan

        def sample_layer(state, observation, prefix_tokens, prefix_mask, prefix_ar_mask, keep_idx, noise):
            if layer_plan is None:
                raise RuntimeError("sample_layer called for a non-layer-pruning method")
            model = nnx.merge(graphdef, state)
            return sample_actions_from_layer_pruned_prefix(
                model,
                observation,
                prefix_tokens,
                prefix_mask,
                prefix_ar_mask,
                keep_idx,
                noise,
                prune_layer=layer_plan.prune_layer,
                num_steps=self._num_steps,
            )

        fastv_layer_index = max(0, int(selector_config.extra.get("fastv_k", 3)) - 1)

        def fastv_prefill_scores(state, prefix_tokens, prefix_mask, prefix_ar_mask, visual_valid):
            """Compiled FastV shallow-prefix attention scoring.

            FastV needs a real shallow-layer language-query attention signal.
            The older path called ``module.apply(..., mutable=...)`` eagerly on
            every robot step, which made the selector several seconds.  Keeping
            the same signal inside a jitted function preserves the scoring
            semantics while avoiding Python/Flax overhead after warmup.
            """
            model = nnx.merge(graphdef, state)
            positions = jnp.cumsum(prefix_mask, axis=1) - 1
            variables = _linen_variables(model.PaliGemma.llm)
            (_, mutable) = model.PaliGemma.llm.module.apply(
                variables,
                [prefix_tokens, None],
                positions=positions,
                mask=make_attn_mask(prefix_mask, prefix_ar_mask),
                mutable=["intermediates"],
            )
            probs = _find_attention_probs(mutable)
            if probs is None:
                raise RuntimeError("PI0.5 attention hook unavailable; FastV refuses proxy scores.")
            probs = jnp.asarray(probs)
            values = probs[max(0, min(fastv_layer_index, probs.shape[0] - 1))]
            visual_len = visual_valid.shape[1]
            query_index = prefix_tokens.shape[1] - 1
            selected = values[..., query_index, :][..., :visual_len]
            scores = jnp.mean(selected, axis=tuple(range(selected.ndim - 1)))
            return jnp.where(visual_valid[0], scores, -jnp.inf)

        self._prepare_prefix_jit = jax.jit(prepare)
        self._sample_prellm_jit = jax.jit(sample)
        self._sample_layer_jit = jax.jit(sample_layer)
        self._fastv_prefill_scores_jit = jax.jit(fastv_prefill_scores)
        self._metadata = dict(base_policy.metadata)
        self._metadata.update(
            {
                "pi05_pruning": True,
                "selector": selector_config.to_json(),
                "num_steps": self._num_steps,
            }
        )

    def _budget_mode(self) -> str:
        """Return one of three static XLA budget tiers for this control step."""
        requested = str(self._selector_config.extra.get("budget_mode", "auto"))
        if requested in {"coarse", "normal", "fine"}:
            return requested
        if requested != "auto":
            raise ValueError(f"Unknown budget_mode={requested}")
        if self._last_actions is None or self._last_actions.shape[0] < 2:
            return "normal"
        delta = np.diff(self._last_actions, axis=0)
        translation = float(np.mean(np.linalg.norm(delta[:, :3], axis=-1)))
        gripper = float(np.mean(np.abs(delta[:, -1]))) if delta.shape[-1] else 0.0
        if gripper > 0.06 or translation < 0.015:
            return "fine"
        if translation > 0.08:
            return "coarse"
        return "normal"

    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._base._input_transform(inputs)
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        self._rng, sample_rng = jax.random.split(self._rng)
        sample_kwargs: dict[str, Any] = {"num_steps": self._num_steps}
        if noise is not None:
            n = jnp.asarray(noise)
            if n.ndim == 2:
                n = n[None, ...]
            sample_kwargs["noise"] = n
        observation = _model.Observation.from_dict(inputs)
        start = time.monotonic()
        if self._selector_config.method == Method.FULL or self._selector_config.prune_rate <= 0:
            # Keep the unpruned baseline on the same official jitted OpenPI
            # policy path used by the base server.  Falling through to
            # model.sample_actions would execute the eager method and inflate
            # the baseline by orders of magnitude.
            actions = self._base._sample_actions(sample_rng, observation, **sample_kwargs)
            prune_info = {
                "method": Method.FULL.value,
                "position": "full",
                "prune_rate": 0.0,
                "physical_visual_deletion": False,
            }
        elif self._selector_config.resolved_position() == PruningPosition.PRE_LLM:
            processed, prefix_tokens, prefix_mask, prefix_ar_mask, visual_valid = self._prepare_prefix_jit(
                self._model_state, observation
            )
            image_names = tuple(processed.images.keys())
            num_images = len(image_names)
            visual_len = int(visual_valid.shape[1])
            if num_images <= 0 or visual_len % num_images:
                raise RuntimeError(f"Invalid PI0.5 visual layout: views={num_images}, tokens={visual_len}")
            patches = visual_len // num_images
            spans = TokenSpans(
                image_spans={name: (i * patches, (i + 1) * patches) for i, name in enumerate(image_names)},
                language_span=(visual_len, int(prefix_tokens.shape[1])),
                prefix_len=int(prefix_tokens.shape[1]),
            )
            prefix = PrefixBundle(
                tokens=prefix_tokens,
                mask=prefix_mask,
                ar_mask=prefix_ar_mask,
                spans=spans,
                visual_valid_mask=visual_valid,
            )
            if noise is None:
                noise_jax = jax.random.normal(
                    sample_rng, (processed.state.shape[0], self._base._model.action_horizon, self._base._model.action_dim)
                )
            else:
                noise_jax = jnp.asarray(sample_kwargs["noise"])
            selector_t0 = time.monotonic()
            selector_inputs = _selector_inputs_from_prefix(prefix, processed, frame_index=self._request_index)
            # Attention baselines are deliberately eager diagnostics.  Their
            # score pass is explicit selector overhead; their rollout below is
            # still compiled from a physically shortened prefix/KV cache.
            method = self._selector_config.method
            if method in {Method.FASTV_PRELLM, Method.FASTV_LAYER}:
                selector_inputs.action_attn_scores = np.asarray(
                    jax.device_get(
                        self._fastv_prefill_scores_jit(
                            self._model_state,
                            prefix_tokens,
                            prefix_mask,
                            prefix_ar_mask,
                            visual_valid,
                        )
                    ),
                    dtype=np.float32,
                )
            elif method == Method.SPECPRUNE_VLA:
                # SpecPrune-VLA is reproduced here as a pre-LLM PI0.5
                # approximation using the paper-level ingredients available
                # before prefix KV prefill: global history, current local
                # semantic evidence, dynamic visual change, geometry prior,
                # and action/proprio speed control.  Do not run an additional
                # eager Gemma attention pass here; that made the selector
                # several seconds per control step and is not needed by the
                # current paper-faithful pre-LLM approximation.
                pass
            elif method in {Method.ACTION_ATTN, Method.VLA_CACHE_PRELLM}:
                diagnostic_model = nnx.merge(self._model_graphdef, self._model_state)
                selector_inputs.action_attn_scores = genuine_action_attention_scores(
                    diagnostic_model, processed, prefix, noise_jax,
                    layer_index=int(self._selector_config.extra.get("attention_layer", -1)),
                )
            elif method == Method.TEXT_ATTN:
                diagnostic_model = nnx.merge(self._model_graphdef, self._model_state)
                selector_inputs.text_attn_scores = genuine_text_attention_scores(
                    diagnostic_model, prefix,
                    layer_index=int(self._selector_config.extra.get("attention_layer", -1)),
                )
            visual_keep = self._selector.select_visual_mask(selector_inputs)
            budget_mode = self._budget_mode()
            # Use the exact user-requested prune_rate for all reported pruning
            # methods.  Earlier bucket tiers (20%/35%/50%) are useful for pure
            # latency experiments but would silently turn P90 into Keep35 for
            # baselines, making success-rate comparisons invalid.
            base_policy = str(self._selector_config.extra.get("base_budget_policy", "per_view_adaptive"))
            actual_mode = "exact_global" if base_policy == "global_topk" else "exact"
            visual_keep, budget_info = fixed_budget_visual_keep(
                prefix,
                visual_keep,
                prune_rate=float(self._selector_config.prune_rate),
                mode=actual_mode,
                wrist_weight=float(self._selector_config.extra.get("wrist_budget_weight", 1.35)),
            )
            selector_ms = (time.monotonic() - selector_t0) * 1000.0
            keep_all = np.ones(spans.prefix_len, dtype=bool)
            keep_all[np.asarray(spans.visual_indices, dtype=np.int64)] = visual_keep
            keep_idx = np.flatnonzero(keep_all).astype(np.int32)
            actions = self._sample_prellm_jit(
                self._model_state,
                processed,
                prefix_tokens,
                prefix_mask,
                prefix_ar_mask,
                jnp.asarray(keep_idx),
                noise_jax,
            )
            prune_info = {
                "kept_prefix_indices": keep_idx,
                "visual_keep_mask": visual_keep,
                "num_visual_tokens": int(visual_keep.size),
                "num_visual_kept": int(visual_keep.sum()),
                "selector": self._selector_config.to_json(),
                "execution": "compiled_fixed_shape_gather_then_pruned_prefix_kv_cache",
                "physical_visual_deletion": True,
                "prefix_len_before": int(prefix_tokens.shape[1]),
                "prefix_len_after": int(keep_idx.size),
                "kv_cache_prefix_len": int(keep_idx.size),
                "selector_overhead_ms": float(selector_ms),
                **budget_info,
            }
        elif self._selector_config.resolved_position() == PruningPosition.LAYER and self._selector_config.method in {
            Method.FASTV_LAYER,
            Method.VLA_PRUNER_LAYER,
        }:
            processed, prefix_tokens, prefix_mask, prefix_ar_mask, visual_valid = self._prepare_prefix_jit(
                self._model_state, observation
            )
            image_names = tuple(processed.images.keys())
            num_images = len(image_names)
            visual_len = int(visual_valid.shape[1])
            if num_images <= 0 or visual_len % num_images:
                raise RuntimeError(f"Invalid PI0.5 visual layout: views={num_images}, tokens={visual_len}")
            patches = visual_len // num_images
            spans = TokenSpans(
                image_spans={name: (i * patches, (i + 1) * patches) for i, name in enumerate(image_names)},
                language_span=(visual_len, int(prefix_tokens.shape[1])),
                prefix_len=int(prefix_tokens.shape[1]),
            )
            prefix = PrefixBundle(
                tokens=prefix_tokens,
                mask=prefix_mask,
                ar_mask=prefix_ar_mask,
                spans=spans,
                visual_valid_mask=visual_valid,
            )
            if noise is None:
                noise_jax = jax.random.normal(
                    sample_rng, (processed.state.shape[0], self._base._model.action_horizon, self._base._model.action_dim)
                )
            else:
                noise_jax = jnp.asarray(sample_kwargs["noise"])
            selector_t0 = time.monotonic()
            selector_inputs = _selector_inputs_from_prefix(prefix, processed, frame_index=self._request_index)
            diagnostic_model = nnx.merge(self._model_graphdef, self._model_state)
            layer_index = int(self._layer_plan.prune_layer) if self._layer_plan is not None else int(self._selector_config.extra.get("fastv_k", 3))
            selector_inputs.action_attn_scores = genuine_fastv_prefill_scores(
                diagnostic_model,
                prefix,
                layer_index=layer_index,
            )
            visual_keep = self._selector.select_visual_mask(selector_inputs)
            visual_keep, budget_info = fixed_budget_visual_keep(
                prefix,
                visual_keep,
                prune_rate=float(self._selector_config.prune_rate),
                mode="exact_global",
                wrist_weight=1.0,
            )
            selector_ms = (time.monotonic() - selector_t0) * 1000.0
            keep_all = np.ones(spans.prefix_len, dtype=bool)
            keep_all[np.asarray(spans.visual_indices, dtype=np.int64)] = visual_keep
            keep_idx = np.flatnonzero(keep_all).astype(np.int32)
            actions, layer_prefix_mask = self._sample_layer_jit(
                self._model_state,
                processed,
                prefix_tokens,
                prefix_mask,
                prefix_ar_mask,
                jnp.asarray(keep_idx),
                noise_jax,
            )
            prune_info = {
                "kept_prefix_indices": keep_idx,
                "visual_keep_mask": visual_keep,
                "num_visual_tokens": int(visual_keep.size),
                "num_visual_kept": int(visual_keep.sum()),
                "selector": self._selector_config.to_json(),
                "execution": "compiled_official_unrolled_gemma_post_layer_gather",
                "physical_visual_deletion": True,
                "prefix_len_before": int(prefix_tokens.shape[1]),
                "prefix_len_after": int(layer_prefix_mask.shape[1]),
                "kv_cache_prefix_len": int(layer_prefix_mask.shape[1]),
                "prune_layer": int(layer_index),
                "selector_overhead_ms": float(selector_ms),
                **budget_info,
            }
        else:
            actions, prune_info = sample_actions_with_pruning(
                self._base._model,
                sample_rng,
                observation,
                self._selector_config,
                frame_index=self._request_index,
                selector_device=self._selector_device,
                selector=self._selector,
                **sample_kwargs,
            )
        # Explicit synchronization is necessary: otherwise asynchronous XLA
        # dispatch makes the reported model latency almost zero.
        actions = jax.block_until_ready(actions)
        model_time = time.monotonic() - start
        outputs = {
            "state": inputs["state"],
            "actions": actions,
        }
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        outputs = self._base._output_transform(outputs)
        outputs["policy_timing"] = {"infer_ms": model_time * 1000.0}
        outputs["pruning_info"] = prune_info
        self._last_actions = np.asarray(outputs["actions"], dtype=np.float32)
        self._request_index += 1
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


def create_pi05_pruning_policy(
    *,
    checkpoint: str,
    method: Method,
    prune_rate: float,
    gate_checkpoint: str | Path | None = None,
    risk_checkpoint: str | Path | None = None,
    selector_device: str = "cuda",
    num_steps: int = 10,
    default_prompt: str | None = None,
    extra: dict[str, Any] | None = None,
    model_config_name: str = "pi05_libero",
    view_min_budget_share: float = 0.40,
    view_max_budget_share: float = 0.60,
    semantic_anchor_ratio: float = 0.05,
    lambda_redundancy: float = 0.04,
) -> Pi05PruningPolicy:
    if method in {Method.OURS_GATE_V1, Method.OURS_V3MIX_GUARDED, Method.OURS_V3MIX_RISK} and not gate_checkpoint:
        raise ValueError(f"{method.value} requires --gate_checkpoint.")
    if method == Method.OURS_V3MIX_RISK and not risk_checkpoint:
        raise ValueError("ours_v3mix_risk requires --risk_checkpoint.")
    cfg = _config.get_config(model_config_name)
    base = _policy_config.create_trained_policy(cfg, checkpoint, default_prompt=default_prompt)
    selector = SelectorConfig(
        method=method,
        prune_rate=float(prune_rate),
        gate_checkpoint=Path(gate_checkpoint) if gate_checkpoint else None,
        risk_checkpoint=Path(risk_checkpoint) if risk_checkpoint else None,
        view_min_budget_share=float(view_min_budget_share),
        view_max_budget_share=float(view_max_budget_share),
        semantic_anchor_ratio=float(semantic_anchor_ratio),
        lambda_redundancy=float(lambda_redundancy),
        enable_guard=method.value in {"ours_v3mix_guarded", "ours_v3mix_risk"},
        enable_risk=method.value == "ours_v3mix_risk",
        extra=extra or {},
    )
    return Pi05PruningPolicy(base, selector, selector_device=selector_device, num_steps=num_steps)
