#!/usr/bin/env python3
"""Measure true PI0/PI0.5 prefix-token deletion on one RLDS observation.

The benchmark deliberately separates selector, prefix prefill and one suffix
denoising step.  It only accepts the compiled ``jnp.take -> short KV cache``
policy path; mask-only or retired wrapper implementations are never imported.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes
from openpi.models import model as model_lib

from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs
from code_for_analysis.pi05_pruning.openpi_adapter import (
    denoise_step_with_pruned_kv,
    prefill_pruned_prefix_kv,
)
from code_for_analysis.pi05_pruning.policy import create_pi05_pruning_policy
from code_for_analysis.pi05_pruning.schema import Method


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    parser.add_argument("--model-config", default="pi05_libero", choices=("pi0_libero", "pi05_libero"))
    parser.add_argument("--method", default="vla_iap", choices=[m.value for m in Method])
    parser.add_argument("--prune-rate", type=float, default=0.7)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--selector-device", default="cpu")
    parser.add_argument("--gate-checkpoint", default=None)
    parser.add_argument("--risk-checkpoint", default=None)
    parser.add_argument("--budget-mode", default="normal", choices=("coarse", "normal", "fine", "auto"))
    return parser.parse_args()


def one_payload(suite: str) -> dict:
    _, _, dataset = iter_rlds_episodes("data/modified_libero_rlds", suite)
    for episode in dataset:
        for step in episode["steps"]:
            payload = extract_step_payload(step)
            if payload is not None:
                return payload
    raise RuntimeError(f"No valid RLDS step found for {suite}")


def mean_ms(fn, repeats: int) -> float:
    values = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        jax.block_until_ready(result)
        values.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(values))


def main() -> None:
    args = parse_args()
    if Method(args.method) == Method.FULL:
        raise ValueError("Use a pruning method; the benchmark always measures its own full reference.")
    extra = {"budget_mode": args.budget_mode}
    policy = create_pi05_pruning_policy(
        checkpoint=args.checkpoint,
        method=Method(args.method),
        prune_rate=args.prune_rate,
        gate_checkpoint=args.gate_checkpoint,
        risk_checkpoint=args.risk_checkpoint,
        selector_device=args.selector_device,
        num_steps=args.num_steps,
        extra=extra,
        model_config_name=args.model_config,
    )
    raw_obs = raw_to_policy_obs(one_payload(args.suite))

    # The policy's own transforms define the official comparison observation.
    transformed = policy._base._input_transform(jax.tree.map(lambda x: x, raw_obs))
    inputs = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], transformed)
    observation = model_lib.Observation.from_dict(inputs)
    model = policy._base._model
    noise = jax.random.normal(jax.random.key(20260623), (1, model.action_horizon, model.action_dim))

    # Warm full and gathered-prefix compilations before recording any latency.
    full_raw = policy._base._sample_actions(jax.random.key(1), observation, num_steps=args.num_steps, noise=noise)
    jax.block_until_ready(full_raw)
    warm_pruned_out = policy.infer(raw_obs, noise=np.asarray(noise[0]))
    prune_info = warm_pruned_out["pruning_info"]
    if not prune_info.get("physical_visual_deletion"):
        raise RuntimeError("Policy did not declare physical visual-token deletion.")
    if int(prune_info["prefix_len_after"]) != int(prune_info["kv_cache_prefix_len"]):
        raise RuntimeError("Pruned prefix and KV cache lengths disagree.")

    def run_full():
        return policy._base._sample_actions(jax.random.key(2), observation, num_steps=args.num_steps, noise=noise)

    def run_pruned():
        return policy.infer(raw_obs, noise=np.asarray(noise[0]))["actions"]

    full_e2e_ms = mean_ms(run_full, args.repeats)
    pruned_e2e_ms = mean_ms(run_pruned, args.repeats)
    # Read metadata after all JIT and selector initialization has settled.  Do
    # not mix first-request compilation into selector overhead.
    pruned_out = policy.infer(raw_obs, noise=np.asarray(noise[0]))
    pruned_actions = np.asarray(pruned_out["actions"], dtype=np.float32)
    prune_info = pruned_out["pruning_info"]

    processed, tokens, mask, ar_mask, _ = policy._prepare_prefix_jit(policy._model_state, observation)
    keep_idx = jnp.asarray(prune_info["kept_prefix_indices"], dtype=jnp.int32)
    full_idx = jnp.arange(tokens.shape[1], dtype=jnp.int32)
    graphdef = policy._model_graphdef

    def prefill(state, obs, tok, token_mask, token_ar_mask, indices):
        current = nnx.merge(graphdef, state)
        return prefill_pruned_prefix_kv(current, tok, token_mask, token_ar_mask, indices)

    def step(state, obs, full_mask, pruned_mask, kv, x, t):
        current = nnx.merge(graphdef, state)
        return denoise_step_with_pruned_kv(current, obs, full_mask, pruned_mask, kv, x, t)

    prefill_jit = jax.jit(prefill)
    step_jit = jax.jit(step)
    full_prefill = prefill_jit(policy._model_state, processed, tokens, mask, ar_mask, full_idx)
    short_prefill = prefill_jit(policy._model_state, processed, tokens, mask, ar_mask, keep_idx)
    jax.block_until_ready(full_prefill)
    jax.block_until_ready(short_prefill)
    full_prefill_ms = mean_ms(lambda: prefill_jit(policy._model_state, processed, tokens, mask, ar_mask, full_idx), args.repeats)
    short_prefill_ms = mean_ms(lambda: prefill_jit(policy._model_state, processed, tokens, mask, ar_mask, keep_idx), args.repeats)
    x = noise
    full_step = step_jit(policy._model_state, processed, mask, full_prefill[0], full_prefill[1], x, jnp.asarray(1.0))
    short_step = step_jit(policy._model_state, processed, mask, short_prefill[0], short_prefill[1], x, jnp.asarray(1.0))
    jax.block_until_ready(full_step)
    jax.block_until_ready(short_step)
    full_step_ms = mean_ms(
        lambda: step_jit(policy._model_state, processed, mask, full_prefill[0], full_prefill[1], x, jnp.asarray(1.0)),
        args.repeats,
    )
    short_step_ms = mean_ms(
        lambda: step_jit(policy._model_state, processed, mask, short_prefill[0], short_prefill[1], x, jnp.asarray(1.0)),
        args.repeats,
    )

    full_output = {"state": inputs["state"], "actions": full_raw}
    full_actions = np.asarray(
        policy._base._output_transform(jax.tree.map(lambda x: np.asarray(x[0]), full_output))["actions"], dtype=np.float32
    )
    report = {
        "status": "passed",
        "model_config": args.model_config,
        "suite": args.suite,
        "method": args.method,
        "prune_rate": float(args.prune_rate),
        "execution": "fixed_shape_jnp_take_before_prefix_kv_prefill",
        "physical_visual_deletion": True,
        "visual_tokens_before": int(prune_info["num_visual_tokens"]),
        "visual_tokens_after": int(prune_info["num_visual_kept"]),
        "prefix_len_before": int(prune_info["prefix_len_before"]),
        "prefix_len_after": int(prune_info["prefix_len_after"]),
        "kv_cache_len_before": int(tokens.shape[1]),
        "kv_cache_len_after": int(prune_info["kv_cache_prefix_len"]),
        "selector_overhead_ms": float(prune_info.get("selector_overhead_ms", 0.0)),
        "full_prefill_ms": full_prefill_ms,
        "pruned_prefill_ms": short_prefill_ms,
        "prefill_speedup": full_prefill_ms / max(short_prefill_ms, 1e-9),
        "full_denoise_step_ms": full_step_ms,
        "pruned_denoise_step_ms": short_step_ms,
        "denoise_step_speedup": full_step_ms / max(short_step_ms, 1e-9),
        "full_end_to_end_ms": full_e2e_ms,
        "pruned_end_to_end_ms": pruned_e2e_ms,
        "end_to_end_speedup": full_e2e_ms / max(pruned_e2e_ms, 1e-9),
        "action_mse": float(np.mean((full_actions - pruned_actions) ** 2)),
        "action_max_abs": float(np.max(np.abs(full_actions - pruned_actions))),
        "budget": {key: value for key, value in prune_info.items() if key in {"budget_mode", "per_view_kept", "valid_visual_tokens", "invalid_visual_tokens_removed", "fixed_visual_keep_ratio"}},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
