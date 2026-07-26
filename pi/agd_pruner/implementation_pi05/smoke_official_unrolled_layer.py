#!/usr/bin/env python3
"""Numerically compare official PI0.5 scan to two-segment scan/gather execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes
from openpi.models import model as model_lib
from openpi.policies import policy_config
from openpi.training import config

from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs
from code_for_analysis.pi05_pruning.openpi_adapter import embed_prefix_with_spans, make_attn_mask
from code_for_analysis.pi05_pruning.unrolled_gemma import unrolled_official_prefix_prune


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--prune_layer", type=int, default=None, help="Single split layer (legacy override).")
    parser.add_argument(
        "--prune_layers",
        default="0,3,9,17",
        help="Comma-separated scan split layers for full-equivalence validation.",
    )
    parser.add_argument(
        "--visual-keep-ratio",
        type=float,
        default=1.0,
        help="Fixed static visual budget for a physical post-layer gather smoke test.",
    )
    parser.add_argument(
        "--skip-full-reference",
        action="store_true",
        help="Only verify a physical shortened execution; omit dense-reference tensors to lower 24 GB GPU peak memory.",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    _, _, dataset = iter_rlds_episodes("data/modified_libero_rlds", args.suite)
    episode = next(iter(dataset))
    payload = next(extract_step_payload(step) for step in list(episode["steps"]) if extract_step_payload(step) is not None)
    policy = policy_config.create_trained_policy(config.get_config("pi05_libero"), "gs://openpi-assets/checkpoints/pi05_libero")
    model = policy._model
    sample = policy._input_transform(raw_to_policy_obs(payload))
    inputs = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], sample)
    observation = model_lib.preprocess_observation(None, model_lib.Observation.from_dict(inputs), train=False)
    prefix = embed_prefix_with_spans(model, observation)
    full = full_k = full_v = None
    if not args.skip_full_reference:
        positions = jnp.cumsum(prefix.mask, axis=1) - 1
        mask = make_attn_mask(prefix.mask, prefix.ar_mask)
        (full_prefix, _), full_kv = model.PaliGemma.llm([prefix.tokens, None], mask=mask, positions=positions)
        full = np.asarray(jax.device_get(full_prefix), dtype=np.float32)
        full_k, full_v = (np.asarray(jax.device_get(value), dtype=np.float32) for value in full_kv)
    layers = [args.prune_layer] if args.prune_layer is not None else [int(x) for x in args.prune_layers.split(",")]
    cases = []
    if not 0.0 < args.visual_keep_ratio <= 1.0:
        raise ValueError("--visual-keep-ratio must be in (0, 1]")
    visual_indices = np.asarray(prefix.spans.visual_indices, dtype=np.int32)
    # Invalid padded image slots have a zero prefix mask and must never consume
    # a budget. Keep a deterministic prefix of each valid view for this shape
    # smoke; method-specific score selection is exercised by policy.py.
    valid_visual = np.asarray(prefix.mask[0, visual_indices], dtype=bool)
    visual_keep = np.zeros(len(visual_indices), dtype=bool)
    valid_indices = np.flatnonzero(valid_visual)
    keep_count = max(1, int(round(len(valid_indices) * args.visual_keep_ratio)))
    visual_keep[valid_indices[:keep_count]] = True
    for prune_layer in layers:
        unrolled = unrolled_official_prefix_prune(
            model,
            prefix.tokens,
            prefix.mask,
            prefix.ar_mask,
            prefix.spans.visual_indices,
            visual_keep,
            prune_layer=prune_layer,
        )
        if full is not None:
            got = np.asarray(jax.device_get(unrolled.prefix_output), dtype=np.float32)
            got_k, got_v = (np.asarray(jax.device_get(value), dtype=np.float32) for value in unrolled.kv_cache)
            prefix_max_abs = float(np.max(np.abs(full - got)))
            prefix_mean_abs = float(np.mean(np.abs(full - got)))
            kv_k_max_abs = float(np.max(np.abs(full_k - got_k)))
            kv_v_max_abs = float(np.max(np.abs(full_v - got_v)))
        else:
            prefix_max_abs = prefix_mean_abs = kv_k_max_abs = kv_v_max_abs = None
        cases.append(
            {
                "prune_layer": int(prune_layer),
                "prefix_max_abs": prefix_max_abs,
                "prefix_mean_abs": prefix_mean_abs,
                "kv_k_max_abs": kv_k_max_abs,
                "kv_v_max_abs": kv_v_max_abs,
                "visual_tokens_before": int(len(visual_indices)),
                "valid_visual_tokens": int(len(valid_indices)),
                "visual_tokens_after": int(visual_keep.sum()),
                "prefix_len_after": int(unrolled.prefix_mask.shape[1]),
                "kv_len_after": int(unrolled.kv_cache[0].shape[2]),
                "physical_visual_deletion": bool(args.visual_keep_ratio < 1.0),
            }
        )
    report = {
        "status": "passed",
        "suite": args.suite,
        "cases": cases,
        "dense_reference_checked": not args.skip_full_reference,
        "prefix_shape": list(prefix.tokens.shape),
        "kv_shape": None if full_k is None else list(full_k.shape),
    }
    if not args.skip_full_reference and args.visual_keep_ratio == 1.0 and max(
        max(case["prefix_max_abs"], case["kv_k_max_abs"], case["kv_v_max_abs"]) for case in cases
    ) >= 2e-2:
        report["status"] = "failed"
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(report)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
