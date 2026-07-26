#!/usr/bin/env python3
"""PI0.5 action-drift MSE with real FM gradients and real attention.

This is deliberately separate from the earlier ``*_from_labels.py`` experiment.
It uses one deterministic RLDS state for each of the ten task instructions in a
LIBERO suite and never falls back to a token-feature proxy:

* ``ours_gradient`` is the norm of d ||v_t||^2 / d e_vis, where ``v_t`` is
  PI0.5's Flow-Matching action-chunk output at a fixed noise/time pair.
* ``action_attn`` is the genuine action-expert attention from denoising action
  queries to visual prefix keys, averaged over layers, heads and action slots.
* ``text_attn`` is genuine language-query-to-visual-key attention.
* the masked third image slot is excluded from every selector and metric.

The evaluation target remains the closed-loop-relevant action drift: MSE between
the full and pre-LLM-pruned PI0.5 action chunks under identical initial noise.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import einops
import jax
import jax.numpy as jnp
import numpy as np
from flax.nnx.bridge import variables as bridge_variables

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "openpi" / "src", ROOT / "openvla-oft"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes, tensor_to_numpy  # noqa: E402
from openpi.models import model as model_lib  # noqa: E402
from openpi.policies import policy_config  # noqa: E402
from openpi.training import config as openpi_config  # noqa: E402

from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs  # noqa: E402
from code_for_analysis.pi05_pruning.openpi_adapter import _apply_prellm_visual_mask, embed_prefix_with_spans, make_attn_mask  # noqa: E402
from code_for_analysis.pi05_pruning.token_selectors import target_keep_count  # noqa: E402


METHODS = ("ours_v1_gradient", "ours_v3mix", "action_attn", "text_attn", "random")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=("libero_spatial", "libero_object", "libero_goal", "libero_10"))
    parser.add_argument("--data_dir", default="data/modified_libero_rlds")
    parser.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--samples_per_suite", type=int, default=10)
    parser.add_argument("--prune_rates", default="0.7,0.5,0.3,0.1")
    parser.add_argument("--num_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260620)
    return parser.parse_args()


def parse_rates(value: str) -> list[float]:
    rates = [float(item) for item in value.replace(",", " ").split()]
    if not rates or any(rate < 0.0 or rate >= 1.0 for rate in rates):
        raise ValueError("--prune_rates must be pruning fractions in [0, 1)")
    return rates


def choose_one_state_per_task(data_dir: str, suite: str, limit: int) -> list[dict]:
    """Select the middle valid state from the first episode of each instruction."""
    _, _, dataset = iter_rlds_episodes(data_dir, suite)
    selected: list[dict] = []
    seen: set[str] = set()
    for episode_index, episode in enumerate(dataset):
        steps = list(episode["steps"])
        if not steps:
            continue
        middle = len(steps) // 2
        probe_order = [middle] + [idx for delta in range(1, len(steps)) for idx in (middle - delta, middle + delta) if 0 <= idx < len(steps)]
        payload = None
        step_index = None
        for candidate in probe_order:
            payload = extract_step_payload(steps[candidate])
            if payload is not None:
                step_index = candidate
                break
        if payload is None or step_index is None:
            continue
        instruction = str(payload["instruction"])
        if instruction in seen:
            continue
        seen.add(instruction)
        selected.append(
            {
                "suite": suite,
                "episode_index": int(episode_index),
                "step_index": int(step_index),
                "instruction": instruction,
                "episode_num_steps": int(len(steps)),
                "payload": payload,
                "expert_actions_raw": np.stack(
                    [
                        np.asarray(tensor_to_numpy(steps[min(step_index + offset, len(steps) - 1)]["action"]), dtype=np.float32).reshape(-1)[:7]
                        for offset in range(10)
                    ],
                    axis=0,
                ),
            }
        )
        if len(selected) >= limit:
            break
    if len(selected) != limit:
        raise RuntimeError(f"{suite}: expected {limit} distinct task instructions, found {len(selected)}")
    return selected


def topk_mask(scores: np.ndarray, prune_rate: float, valid: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    if scores.size != valid.size:
        raise ValueError("score and valid masks must have the same length")
    candidates = np.flatnonzero(valid)
    keep_count = target_keep_count(int(candidates.size), prune_rate)
    keep = np.zeros(scores.size, dtype=bool)
    if keep_count == 0:
        return keep
    order = np.argsort(-scores[candidates], kind="stable")[:keep_count]
    keep[candidates[order]] = True
    return keep


def output_actions(policy, inputs: dict, actions) -> np.ndarray:
    output = {"state": inputs["state"], "actions": actions}
    output = jax.tree.map(lambda value: np.asarray(value[0]), output)
    return np.asarray(policy._output_transform(output)["actions"], dtype=np.float32)


def sample_pruned_actions(model, rng, observation, visual_keep: np.ndarray, *, num_steps: int, noise):
    observation = model_lib.preprocess_observation(None, observation, train=False)
    batch_size = observation.state.shape[0]
    prefix = embed_prefix_with_spans(model, observation)
    prefix_tokens, prefix_mask, prefix_ar_mask, keep_indices = _apply_prellm_visual_mask(prefix, visual_keep)
    prefix_attention = make_attn_mask(prefix_mask, prefix_ar_mask)
    # Deleting visual tokens must not renumber the surviving RoPE positions.
    # `keep_indices` are physical tensor indices; PI0.5's masked third image
    # slot occupies indices but not RoPE positions, so gather the official
    # full-prefix coordinates rather than using raw indices directly.
    full_prefix_positions = jnp.cumsum(prefix.mask, axis=1) - 1
    positions = jnp.take(full_prefix_positions, jnp.asarray(keep_indices, dtype=jnp.int32), axis=1)
    _, kv_cache = model.PaliGemma.llm([prefix_tokens, None], mask=prefix_attention, positions=positions)
    dt = -1.0 / num_steps

    def step(carry):
        x_t, time_value = carry
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
            observation, x_t, jnp.broadcast_to(time_value, batch_size)
        )
        suffix_attention = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_cross_attention = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attention = jnp.concatenate([prefix_cross_attention, suffix_attention], axis=-1)
        suffix_positions = jnp.sum(prefix.mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        _, suffix_output = model.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attention,
            positions=suffix_positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )[0]
        velocity = model.action_out_proj(suffix_output[:, -model.action_horizon :])
        return x_t + dt * velocity, time_value + dt

    def condition(carry):
        return carry[1] >= -dt / 2

    actions, _ = jax.lax.while_loop(condition, step, (noise, 1.0))
    return actions, {"kept_prefix_indices": np.asarray(keep_indices).tolist()}


def _linen_variables(llm):
    attrs = {name: getattr(llm, name) for name in llm.linen_attributes}
    return bridge_variables.nnx_attrs_to_linen_vars(attrs)


def _find_attention_probs(tree):
    """Find the single attention-probability sowed collection in a nested Flax tree."""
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


def _attention_scores(array, query_indices: np.ndarray, visual_indices: np.ndarray) -> np.ndarray:
    values = np.asarray(jax.device_get(array), dtype=np.float32)
    # nn.scan contributes a leading layer axis; all axes before T/S are averaged.
    if values.ndim < 2:
        raise RuntimeError(f"unexpected attention tensor shape {values.shape}")
    selected = values[..., query_indices, :][..., visual_indices]
    return np.asarray(selected.mean(axis=tuple(range(selected.ndim - 1))), dtype=np.float32)


class TrueGradientKernel:
    """Reusable JIT kernel for full-dataset V1/V2 label generation.

    Unlike the visualization path below, this deliberately does not materialize
    attention probabilities.  Its compiled function is created once per loaded
    PI0.5 policy and reused for every identically shaped RLDS state.
    """

    def __init__(self, model):
        self.model = model
        self.variables = _linen_variables(model.PaliGemma.llm)
        self.action_kernel = jnp.asarray(model.action_out_proj.kernel.value)
        self.action_bias = jnp.asarray(model.action_out_proj.bias.value)
        module = model.PaliGemma.llm.module
        horizon = int(model.action_horizon)

        def objectives(variables, prefix_tokens, suffix_tokens, positions, attention_mask, adarms_cond, expert_velocity, kernel, bias):
            outputs, _ = module.apply(
                variables,
                [prefix_tokens, suffix_tokens],
                positions=positions,
                mask=attention_mask,
                adarms_cond=[None, adarms_cond],
            )
            action_hidden = outputs[1][:, -horizon:]
            velocity = jnp.einsum("btd,df->btf", action_hidden, kernel) + bias
            return jnp.stack((jnp.mean(jnp.square(velocity)), jnp.mean(jnp.square(velocity - expert_velocity))))

        self._objectives = jax.jit(objectives)
        self._gradients = jax.jit(jax.jacrev(objectives, argnums=1))

    def scores(self, observation, noise, expert_actions):
        observation = model_lib.preprocess_observation(None, observation, train=False)
        prefix = embed_prefix_with_spans(self.model, observation)
        visual_indices = np.asarray(prefix.spans.visual_indices, dtype=np.int64)
        valid = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
        if int(valid.sum()) != 512 or valid.size != 768 or valid[512:].any():
            raise RuntimeError(f"expected exactly two valid 256-token LIBERO views, got {valid.sum()}/{valid.size}")
        time_value = jnp.full((observation.state.shape[0],), 0.3, dtype=jnp.float32)  # optimal t*
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.model.embed_suffix(observation, noise, time_value)
        input_mask = jnp.concatenate([prefix.mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix.ar_mask, suffix_ar_mask], axis=0)
        attention_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        expert_velocity = noise - jnp.asarray(expert_actions, dtype=noise.dtype)[None, ...]
        common = (self.variables, prefix.tokens, suffix_tokens, positions, attention_mask, adarms_cond, expert_velocity, self.action_kernel, self.action_bias)
        gradients = self._gradients(*common)
        objective_values = self._objectives(*common)
        v1 = np.array(jax.device_get(jnp.linalg.norm(gradients[0, 0, visual_indices, :].astype(jnp.float32), axis=-1)), dtype=np.float32, copy=True)
        v2 = np.array(jax.device_get(jnp.linalg.norm(gradients[1, 0, visual_indices, :].astype(jnp.float32), axis=-1)), dtype=np.float32, copy=True)
        v1[~valid] = -np.inf
        v2[~valid] = -np.inf
        return v1, v2, float(jax.device_get(objective_values[1])), {
            "num_visual_tokens": int(valid.size),
            "num_valid_visual_tokens": int(valid.sum()),
            "valid_tokens_per_view": [int(valid[:256].sum()), int(valid[256:512].sum()), int(valid[512:].sum())],
            "prefix_len": int(prefix.spans.prefix_len),
        }


def real_scores(model, observation, noise, expert_actions, *, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, dict]:
    """Return gradient/action-attention/text-attention/random scores for visual slots."""
    observation = model_lib.preprocess_observation(None, observation, train=False)
    prefix = embed_prefix_with_spans(model, observation)
    visual_indices = np.asarray(prefix.spans.visual_indices, dtype=np.int64)
    valid = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
    if int(valid.sum()) != 512 or valid.size != 768 or valid[512:].any():
        raise RuntimeError(f"expected exactly two valid 256-token LIBERO views, got {valid.sum()}/{valid.size}")

    time_value = jnp.full((observation.state.shape[0],), 0.3, dtype=jnp.float32)  # optimal t*
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(observation, noise, time_value)
    input_mask = jnp.concatenate([prefix.mask, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([prefix.ar_mask, suffix_ar_mask], axis=0)
    attention_mask = make_attn_mask(input_mask, ar_mask)
    positions = jnp.cumsum(input_mask, axis=1) - 1
    variables = _linen_variables(model.PaliGemma.llm)

    def velocity_from_prefix(prefix_tokens):
        outputs, _ = model.PaliGemma.llm.module.apply(
            variables,
            [prefix_tokens, suffix_tokens],
            positions=positions,
            mask=attention_mask,
            adarms_cond=[None, adarms_cond],
        )
        return model.action_out_proj(outputs[1][:, -model.action_horizon :])

    expert_velocity = noise - jnp.asarray(expert_actions, dtype=noise.dtype)[None, ...]

    def objectives(prefix_tokens):
        velocity = velocity_from_prefix(prefix_tokens)
        return jnp.stack((jnp.mean(jnp.square(velocity)), jnp.mean(jnp.square(velocity - expert_velocity))))

    gradients = jax.jacrev(objectives)(prefix.tokens)
    v1_scores = jnp.linalg.norm(gradients[0, 0, visual_indices, :].astype(jnp.float32), axis=-1)
    v2_scores = jnp.linalg.norm(gradients[1, 0, visual_indices, :].astype(jnp.float32), axis=-1)
    residual_error = float(jax.device_get(objectives(prefix.tokens)[1]))

    (_, mutable) = model.PaliGemma.llm.module.apply(
        variables,
        [prefix.tokens, suffix_tokens],
        positions=positions,
        mask=attention_mask,
        adarms_cond=[None, adarms_cond],
        mutable=["intermediates"],
    )
    probs = _find_attention_probs(mutable)
    if probs is None:
        raise RuntimeError("PI0.5 attention hook was not returned; refusing to use a proxy")
    prefix_len = int(prefix.spans.prefix_len)
    action_queries = np.arange(prefix_len, prefix_len + model.action_horizon, dtype=np.int64)
    action_scores = _attention_scores(probs, action_queries, visual_indices)
    if prefix.spans.language_span is None:
        raise RuntimeError("PI0.5 prefix has no language span")
    language_start, language_end = prefix.spans.language_span
    text_queries = np.arange(language_start, language_end, dtype=np.int64)
    text_scores = _attention_scores(probs, text_queries, visual_indices)
    random_scores = np.random.default_rng(seed).random(valid.size, dtype=np.float32)

    # Protect the padding view from accidental ranking even if a future model
    # happens to emit nonzero values there.
    arrays = [np.asarray(jax.device_get(v1_scores), dtype=np.float32), np.asarray(jax.device_get(v2_scores), dtype=np.float32), action_scores, text_scores, random_scores]
    arrays = [np.where(valid, value, -np.inf).astype(np.float32) for value in arrays]
    meta = {
        "num_visual_tokens": int(valid.size),
        "num_valid_visual_tokens": int(valid.sum()),
        "valid_tokens_per_view": [int(valid[:256].sum()), int(valid[256:512].sum()), int(valid[512:].sum())],
        "prefix_len": prefix_len,
    }
    return arrays[0], arrays[1], arrays[2], arrays[3], arrays[4], residual_error, meta


def normalize_valid(scores: np.ndarray, valid: np.ndarray) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float32).copy()
    finite = values[valid]
    lo, hi = float(finite.min()), float(finite.max())
    if hi - lo <= 1e-8:
        values[valid] = 0.0
    else:
        values[valid] = (values[valid] - lo) / (hi - lo)
    values[~valid] = -np.inf
    return values


def v3mix_scores(v1: np.ndarray, v2: np.ndarray, residual_error: float, q50: float, q90: float, valid: np.ndarray) -> tuple[np.ndarray, float]:
    self_norm = normalize_valid(v1, valid)
    residual_norm = normalize_valid(v2, valid)
    if q90 <= q50 + 1e-12:
        alpha = 0.30
    else:
        alpha = float(np.clip((residual_error - q50) / (q90 - q50), 0.0, 1.0)) * 0.30
    mixed = np.full_like(self_norm, -np.inf)
    mixed[valid] = (1.0 - alpha) * self_norm[valid] + alpha * residual_norm[valid] + 0.20 * np.sqrt(np.maximum(self_norm[valid] * residual_norm[valid], 0.0))
    if residual_error > q90:
        mixed[valid] = 0.95 * mixed[valid] + 0.05 * residual_norm[valid]
    mixed[~valid] = -np.inf
    return mixed.astype(np.float32), alpha


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rates = parse_rates(args.prune_rates)
    selected = choose_one_state_per_task(args.data_dir, args.suite, args.samples_per_suite)
    manifest = [{key: value for key, value in row.items() if key not in {"payload", "expert_actions_raw"}} for row in selected]
    (output_dir / "task_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    policy = policy_config.create_trained_policy(openpi_config.get_config("pi05_libero"), args.checkpoint)
    model = policy._model
    prepared: list[dict] = []
    started = time.time()
    for sample_index, row in enumerate(selected):
        sample = policy._input_transform(raw_to_policy_obs(row["payload"]))
        inputs = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], sample)
        observation = model_lib.Observation.from_dict(inputs)
        rng = jax.random.PRNGKey(args.seed + sample_index)
        noise = jax.random.normal(rng, (1, model.action_horizon, model.action_dim))
        full_actions = model.sample_actions(rng, observation, num_steps=args.num_steps, noise=noise)
        full_output = output_actions(policy, inputs, full_actions)
        action_stats = np.asarray(row["expert_actions_raw"], dtype=np.float32)
        norm_stats = json.loads(Path("assets/pi05_libero/physical-intelligence/libero/norm_stats.json").read_text())["norm_stats"]["actions"]
        expert_actions = (action_stats - np.asarray(norm_stats["mean"], dtype=np.float32)) / (np.asarray(norm_stats["std"], dtype=np.float32) + 1e-6)
        # PI0.5 trains with a 32-D padded action representation while LIBERO
        # exposes seven physical controls.  Match the official model input.
        expert_actions = np.pad(expert_actions, ((0, 0), (0, model.action_dim - expert_actions.shape[-1])))
        v1, v2, action_attention, text_attention, random_scores, residual_error, score_meta = real_scores(
            model, observation, noise, expert_actions, seed=args.seed + sample_index * 7919
        )
        prepared.append({
            "row": row,
            "sample_index": sample_index,
            "noise": np.asarray(noise),
            "full_output": full_output,
            "v1": v1,
            "v2": v2,
            "action_attention": action_attention,
            "text_attention": text_attention,
            "random_scores": random_scores,
            "residual_error": residual_error,
            "score_meta": score_meta,
        })
        print(f"[PI05_TRUE_CAUSAL_LABELS] {args.suite} {sample_index + 1}/{len(selected)}", flush=True)

    residual_values = np.asarray([item["residual_error"] for item in prepared], dtype=np.float32)
    q50, q90 = float(np.quantile(residual_values, 0.50)), float(np.quantile(residual_values, 0.90))
    results: list[dict] = []
    for item in prepared:
        row = item["row"]
        sample_index = item["sample_index"]
        sample = policy._input_transform(raw_to_policy_obs(row["payload"]))
        inputs = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], sample)
        observation = model_lib.Observation.from_dict(inputs)
        rng = jax.random.PRNGKey(args.seed + sample_index)
        noise = jnp.asarray(item["noise"])
        valid = np.isfinite(item["v1"])
        mixed, lambda_t = v3mix_scores(item["v1"], item["v2"], item["residual_error"], q50, q90, valid)
        scores = {
            "ours_v1_gradient": item["v1"],
            "ours_v3mix": mixed,
            "action_attn": item["action_attention"],
            "text_attn": item["text_attention"],
            "random": item["random_scores"],
        }
        for prune_rate in rates:
            for method, score in scores.items():
                keep = topk_mask(score, prune_rate, valid)
                pruned_actions, keep_meta = sample_pruned_actions(model, rng, observation, keep, num_steps=args.num_steps, noise=noise)
                pruned_output = output_actions(policy, inputs, pruned_actions)
                results.append(
                    {
                        "suite": args.suite,
                        "sample_index": sample_index,
                        "episode_index": row["episode_index"],
                        "step_index": row["step_index"],
                        "instruction": row["instruction"],
                        "method": method,
                        "prune_rate": prune_rate,
                        "keep_rate": 1.0 - prune_rate,
                        # Each pruned action must be compared against the Full
                        # action from the same RLDS state, not the final state
                        # left in the preparation loop's local variable.
                        "action_mse": float(np.mean(np.square(pruned_output - item["full_output"]))),
                        "action_mae": float(np.mean(np.abs(pruned_output - item["full_output"]))),
                        "action_drift_norm": float(np.linalg.norm(pruned_output - item["full_output"])),
                        "num_visual_kept": int(keep.sum()),
                        "v3mix_lambda_t": float(lambda_t),
                        "v2_residual_error": float(item["residual_error"]),
                        "v2_q50": q50,
                        "v2_q90": q90,
                        **item["score_meta"],
                        **keep_meta,
                    }
                )
        print(f"[PI05_TRUE_CAUSAL_MSE] {args.suite} {sample_index + 1}/{len(selected)}", flush=True)

    summary_rows = []
    for prune_rate in rates:
        ours_values = [
            item["action_mse"]
            for item in results
            if item["prune_rate"] == prune_rate and item["method"] == "ours_v3mix"
        ]
        ours = float(np.mean(ours_values))
        for method in METHODS:
            values = [item["action_mse"] for item in results if item["prune_rate"] == prune_rate and item["method"] == method]
            summary_rows.append(
                {
                    "suite": args.suite,
                    "method": method,
                    "prune_rate": prune_rate,
                    "keep_rate": 1.0 - prune_rate,
                    "num_samples": len(values),
                    "action_mse": float(np.mean(values)),
                    "action_mse_std": float(np.std(values)),
                    "mse_ratio_vs_ours_v3mix": float(np.mean(values) / max(float(ours), 1e-12)),
                }
            )
    summary = {
        "schema_version": "pi05_true_fm_causal_mse_v1",
        "score_definitions": {
            "ours_v1_gradient": "norm of d mean(v_t^2) / d visual prefix embedding at t=0.5",
            "ours_v3mix": "adaptive mix of real V1 self-action and real V2 expert-residual gradients",
            "v2_expert_residual": "norm of d mean((v_t - (noise-a_expert))^2) / d visual prefix embedding",
            "action_attn": "actual action-expert denoising-query attention to visual prefix keys",
            "text_attn": "actual language-query attention to visual prefix keys",
            "random": "deterministic uniform scores on valid visual tokens",
        },
        "samples_per_suite": args.samples_per_suite,
        "prune_rates": rates,
        "elapsed_s": time.time() - started,
        "rows": summary_rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "per_sample.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results), encoding="utf-8")
    try:
        import pandas as pd

        pd.DataFrame(summary_rows).to_csv(output_dir / "summary.csv", index=False)
        pd.DataFrame(results).to_csv(output_dir / "per_sample.csv", index=False)
    except ImportError:
        pass
    print(f"[PI05_TRUE_CAUSAL_DONE] {output_dir}", flush=True)


if __name__ == "__main__":
    main()
