#!/usr/bin/env python3
"""Generate PI0.5 V1/V2-style teacher scores from cached token features.

This is the first real, cache-backed label path for PI0.5.  It keeps the
teacher format compatible with the Gate trainer while we wire the heavier
gradient/action-drift generator.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--label_version", choices=["v1", "v2"], default="v1")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def norm_scores(x):
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0)
    x -= float(x.min())
    if float(x.max()) > 1e-8:
        x /= float(x.max())
    s = x / max(float(x.sum()), 1e-8)
    log = np.log1p(x).astype(np.float32)
    max_norm = x / max(float(x.max()), 1e-8)
    return x.astype(np.float32), s.astype(np.float32), max_norm.astype(np.float32), log / max(float(log.sum()), 1e-8)


def summary_for(suite: str, rows: list[dict], args, cache: Path) -> dict:
    return {
        "schema_version": f"pi05_gradient_causal_{args.label_version}_rlds_summary_v1",
        "suite": suite,
        "num_labels": len(rows),
        "num_records": len(rows),
        "samples_per_episode": rows[0].get("samples_per_episode") if rows else None,
        "source_cache": str(cache),
        "label_version": args.label_version,
        "created_at_unix": time.time(),
    }


def main():
    args = parse_args()
    cache = Path(args.cache_dir)
    out = Path(args.output_dir)
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"{out} exists; pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    records = []
    for info in index["shards"]:
        shard = torch.load(cache / "shards" / info["file"], map_location="cpu", weights_only=False)["records"]
        for rec in shard:
            feat = rec["token_feat"].float().numpy()
            if args.label_version == "v1":
                raw = np.linalg.norm(feat - feat.mean(axis=0, keepdims=True), axis=-1)
                objective = "feature_self_action_proxy_norm"
            else:
                instr = rec["instr_embed"].float().numpy()
                denom = np.linalg.norm(feat, axis=-1) * max(float(np.linalg.norm(instr)), 1e-8)
                raw = np.maximum((feat @ instr[: feat.shape[1]]) / np.maximum(denom, 1e-8), 0.0)
                objective = "expert_residual_text_action_proxy"
            raw01, sum_norm, max_norm, log_norm = norm_scores(raw)
            meta = dict(rec["meta"])
            state = rec.get("state")
            actions = rec.get("actions")
            state_np = state.float().numpy().astype(np.float32) if state is not None else None
            action_np = actions.float().numpy().astype(np.float32) if actions is not None else None
            records.append({
                **meta,
                "schema_version": f"pi05_gradient_causal_{args.label_version}_rlds_proxy",
                "source_type": meta.get("source_type", "rlds_demo_episode"),
                "source_suite": meta.get("suite"),
                "label_version": args.label_version,
                "label_type": "pi05_proxy_teacher_scores_from_rlds_feature_cache",
                "objective": objective,
                "objective_value": float(raw01.sum()),
                "causal_scores_raw": raw01,
                "causal_scores": raw01,
                "causal_scores_sum_norm": sum_norm,
                "causal_scores_max_norm": max_norm,
                "causal_scores_log1p_sum_norm": log_norm,
                "num_vis_tokens": int(raw01.size),
                "state": state_np,
                "full_action": action_np,
                "teacher_action": action_np,
                "image_names": meta.get("image_names", ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]),
                "image_shapes": meta.get("image_shapes"),
                "image_sha1": meta.get("image_sha1"),
                "image_storage": meta.get("image_storage", "none"),
                "images": None,
                "gradient_target": "pi05_prefix_token_feature_proxy",
                "hidden_alignment": "openpi_pi05_prefix_tokens_before_gemma_llm",
                "checkpoint_path": meta.get("checkpoint_path"),
                "success_assumption": "RLDS demonstration frame is treated as expert context.",
                "created_at_unix": time.time(),
            })
    with (out / "gradient_labels_all.pkl").open("wb") as f:
        pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)
    by_suite = defaultdict(list)
    for r in records:
        by_suite[str(r.get("suite", "unknown"))].append(r)
    for suite, rows in sorted(by_suite.items()):
        with (out / f"gradient_labels_{suite}.pkl").open("wb") as f:
            pickle.dump(rows, f, protocol=pickle.HIGHEST_PROTOCOL)
        (out / f"gradient_labels_{suite}_summary.json").write_text(
            json.dumps(summary_for(suite, rows, args, cache), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    (out / "manifest.json").write_text(json.dumps({
        "schema_version": f"pi05_{args.label_version}_manifest",
        "num_labels": len(records),
        "source_cache": str(cache),
        "label_version": args.label_version,
        "suites": {k: len(v) for k, v in sorted(by_suite.items())},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[LABEL_DONE] {args.label_version}: {len(records)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
