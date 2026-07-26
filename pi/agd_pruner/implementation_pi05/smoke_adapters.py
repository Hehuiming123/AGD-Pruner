#!/usr/bin/env python3
"""Closed-loop smoke tests for PI0.5 pruning adapter registry."""

from __future__ import annotations

import json

import numpy as np

from code_for_analysis.pi05_pruning.layer_kv_adapters import (
    compress_gemma_kv_cache,
    kv_keep_indices,
    make_layer_pruning_plan,
)
from code_for_analysis.pi05_pruning.schema import Method, SelectorConfig
from code_for_analysis.pi05_pruning.token_selectors import Pi05Selector, SelectorInputs


def main():
    rng = np.random.default_rng(7)
    x = SelectorInputs(
        token_features=rng.normal(size=(128, 2048)).astype("float32"),
        view_lengths=[64, 64],
        instruction_embedding=rng.normal(size=(2048,)).astype("float32"),
        action_attn_scores=rng.random(128, dtype=np.float32),
        text_attn_scores=rng.random(128, dtype=np.float32),
        semantic_scores=rng.random(128, dtype=np.float32),
    )
    methods = [
        Method.VLA_IAP,
        Method.VLA_ADP,
        Method.SPECPRUNE_VLA,
        Method.VLA_PRUNER_PRELLM,
        Method.VLA_PRUNER_LAYER,
        Method.FASTV_PRELLM,
        Method.FASTV_LAYER,
        Method.VLA_CACHE_PRELLM,
        Method.VLA_CACHE_KV,
        Method.RANDOM,
    ]
    rows = []
    for method in methods:
        cfg = SelectorConfig(method=method, prune_rate=0.7)
        mask = Pi05Selector(cfg, device="cpu").select_visual_mask(x)
        row = {
            "method": method.value,
            "position": cfg.resolved_position().value,
            "kept": int(mask.sum()),
            "total": int(mask.size),
        }
        if method in {Method.FASTV_LAYER, Method.VLA_PRUNER_LAYER}:
            row["layer_plan"] = make_layer_pruning_plan(cfg).to_json()
        rows.append(row)

    keep_idx = kv_keep_indices(150, list(range(128)), np.r_[np.ones(38, dtype=bool), np.zeros(90, dtype=bool)])
    k = np.zeros((18, 1, 150, 1, 256), dtype=np.float32)
    v = np.zeros_like(k)
    ck, cv = compress_gemma_kv_cache((k, v), keep_idx)
    payload = {
        "registry": rows,
        "kv_cache_before": list(k.shape),
        "kv_cache_after": list(ck.shape),
        "kv_keep_len": int(len(keep_idx)),
    }
    payload["layer_pruning_gate"] = {
        "status": "not_a_numerical_certificate",
        "required_smoke": "smoke_official_unrolled_layer.py",
        "reason": (
            "Registry/KV shape checks cannot validate scanned official PI0.5 weights. "
            "True FastV/VLA-Pruner layer experiments remain fail-closed until the official scan-equivalence report passes."
        ),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
