#!/usr/bin/env python3
"""Hard correctness audit for compiled PI0.5 pre-LLM token deletion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes
from openpi.models import model as model_lib

from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs
from code_for_analysis.pi05_pruning.openpi_adapter import PrefixBundle, _selector_inputs_from_prefix
from code_for_analysis.pi05_pruning.policy import create_pi05_pruning_policy
from code_for_analysis.pi05_pruning.schema import Method, SelectorConfig, TokenSpans
from code_for_analysis.pi05_pruning.token_selectors import Pi05Selector


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    _, _, dataset = iter_rlds_episodes("data/modified_libero_rlds", args.suite)
    episode = next(iter(dataset))
    payload = next(extract_step_payload(step) for step in list(episode["steps"]) if extract_step_payload(step) is not None)
    policy = create_pi05_pruning_policy(
        checkpoint="gs://openpi-assets/checkpoints/pi05_libero",
        method=Method.VLA_IAP,
        prune_rate=0.7,
        selector_device="cpu",
        num_steps=10,
    )
    inputs = policy._base._input_transform(raw_to_policy_obs(payload))
    inputs = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], inputs)
    observation = model_lib.Observation.from_dict(inputs)
    processed, tokens, mask, ar_mask, visual_valid = policy._prepare_prefix_jit(policy._model_state, observation)
    noise = jax.random.normal(jax.random.key(17), (1, policy._base._model.action_horizon, policy._base._model.action_dim))
    # Full official sampling and the compiled pruning route with every prefix
    # index retained must be numerically equivalent under identical noise.
    full = policy._base._sample_actions(jax.random.key(3), observation, num_steps=10, noise=noise)
    all_idx = jnp.arange(tokens.shape[1], dtype=jnp.int32)
    kept_all = policy._sample_prellm_jit(policy._model_state, processed, tokens, mask, ar_mask, all_idx, noise)
    delta = np.asarray(jax.device_get(full - kept_all), dtype=np.float32)

    image_names = tuple(processed.images.keys())
    visual_len = int(visual_valid.shape[1])
    patches = visual_len // len(image_names)
    spans = TokenSpans(
        image_spans={name: (i * patches, (i + 1) * patches) for i, name in enumerate(image_names)},
        language_span=(visual_len, int(tokens.shape[1])),
        prefix_len=int(tokens.shape[1]),
    )
    prefix = PrefixBundle(tokens=tokens, mask=mask, ar_mask=ar_mask, spans=spans, visual_valid_mask=visual_valid)
    selector = Pi05Selector(SelectorConfig(method=Method.VLA_IAP, prune_rate=0.7), device="cpu")
    selector_inputs = _selector_inputs_from_prefix(prefix, processed, frame_index=0)
    keep = selector.select_visual_mask(selector_inputs)
    valid = np.asarray(selector_inputs.valid_token_mask, dtype=bool)
    lengths = selector_inputs.view_lengths
    offsets = np.cumsum([0, *lengths])
    report = {
        "status": "passed",
        "suite": args.suite,
        "p0_full_equivalence": {
            "action_mse": float(np.mean(delta * delta)),
            "action_max_abs": float(np.max(np.abs(delta))),
            "action_shape": list(delta.shape),
        },
        "p70_iap_mask": {
            "visual_slots": int(keep.size),
            "valid_slots": int(valid.sum()),
            "kept_valid": int((keep & valid).sum()),
            "kept_invalid": int((keep & ~valid).sum()),
            "expected_kept": int(round(valid.sum() * 0.30)),
            "per_view_valid": [int(valid[offsets[i] : offsets[i + 1]].sum()) for i in range(len(lengths))],
            "per_view_kept": [int(keep[offsets[i] : offsets[i + 1]].sum()) for i in range(len(lengths))],
            "prefix_len_full": int(tokens.shape[1]),
            "prefix_len_p70": int(tokens.shape[1] - valid.sum() + (keep & valid).sum()),
        },
    }
    # The two JIT boundaries exercise equivalent BF16 kernels through slightly
    # different XLA fusion plans.  This threshold is far below action-scale
    # variation while accepting normal BF16 rounding (observed ~2e-7 MSE).
    if report["p0_full_equivalence"]["action_mse"] > 1e-6 or report["p70_iap_mask"]["kept_invalid"]:
        report["status"] = "failed"
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "passed":
        raise RuntimeError(report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
