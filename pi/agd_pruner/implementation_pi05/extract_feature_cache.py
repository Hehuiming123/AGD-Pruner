#!/usr/bin/env python3
"""Build a PI0.5 prefix-token feature cache from real LIBERO samples."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch

from openpi.models import model as _model
from openpi.policies import policy_config
from openpi.training import config as _config

from code_for_analysis.pi05_pruning.data_utils import iter_model_samples
from code_for_analysis.pi05_pruning.openpi_adapter import embed_prefix_with_spans
from code_for_analysis.pi05_pruning.token_selectors import view_metadata


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_samples", type=int, default=512)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--stride", type=int, default=None)
    p.add_argument("--shard_size", type=int, default=64)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.output_dir)
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"{out} exists; pass --overwrite")
    (out / "shards").mkdir(parents=True, exist_ok=True)

    cfg = _config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    model = policy._model
    rows = []
    shard, shard_infos = [], []
    t0 = time.time()

    def flush():
        nonlocal shard
        if not shard:
            return
        sid = len(shard_infos)
        name = f"shard_{sid:05d}.pt"
        torch.save({
            "records": shard,
            "schema_version": "pi05_feature_cache_v1",
        }, out / "shards" / name)
        shard_infos.append({"file": name, "num_records": len(shard)})
        shard = []

    for local_i, (idx, sample) in enumerate(iter_model_samples(args.num_samples, offset=args.offset, stride=args.stride)):
        batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], sample)
        obs = _model.Observation.from_dict(batched)
        prefix = embed_prefix_with_spans(model, obs)
        visual_idx = np.asarray(prefix.spans.visual_indices, dtype=np.int64)
        view_lengths = [end - start for start, end in prefix.spans.image_spans.values()]
        pos, cam = view_metadata(view_lengths)
        feat = np.asarray(jax.device_get(prefix.tokens[0, visual_idx, :]), dtype=np.float16)
        lang = None
        if prefix.spans.language_span is not None:
            s, e = prefix.spans.language_span
            lang = np.asarray(jax.device_get(prefix.tokens[0, s:e, :]), dtype=np.float32).mean(axis=0).astype(np.float16)
        state = np.asarray(sample["state"], dtype=np.float32)
        actions = np.asarray(sample.get("actions"), dtype=np.float32)
        meta = {
            "dataset_index": int(idx),
            "local_index": int(local_i),
            "num_visual_tokens": int(feat.shape[0]),
            "view_lengths": [int(x) for x in view_lengths],
            "prefix_len": int(prefix.spans.prefix_len),
        }
        shard.append({
            "meta": meta,
            "token_feat": torch.from_numpy(feat),
            "instr_embed": torch.from_numpy(lang) if lang is not None else None,
            "pos": torch.from_numpy(pos.astype(np.float32)),
            "cam_id": torch.from_numpy(cam.astype(np.int64)),
            "state": torch.from_numpy(state.astype(np.float32)),
            "actions": torch.from_numpy(actions.astype(np.float32)),
        })
        rows.append(meta)
        if len(shard) >= args.shard_size:
            flush()
        if (local_i + 1) % 16 == 0:
            print(f"[CACHE] {local_i+1}/{args.num_samples}", flush=True)
    flush()
    index = {
        "schema_version": "pi05_feature_cache_v1",
        "num_records": len(rows),
        "shards": shard_infos,
        "created_at_unix": time.time(),
        "elapsed_s": time.time() - t0,
        "checkpoint": args.checkpoint,
    }
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[CACHE_DONE] {len(rows)} -> {out}", flush=True)


if __name__ == "__main__":
    main()

