#!/usr/bin/env python3
"""Build a PI0.5 prefix-token feature cache from modified LIBERO RLDS frames."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OPENPI_ROOT = ROOT / "openpi" / "src"
OPENVLA_OFT = ROOT / "openvla-oft"
for p in (ROOT, OPENPI_ROOT, OPENVLA_OFT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes, sample_indices  # noqa: E402
from causal_pruning.common.rlds_utils import image_sha1  # noqa: E402
from openpi.models import model as _model  # noqa: E402
from openpi.policies import policy_config  # noqa: E402
from openpi.training import config as _config  # noqa: E402

from code_for_analysis.pi05_pruning.openpi_adapter import embed_prefix_with_spans  # noqa: E402
from code_for_analysis.pi05_pruning.token_selectors import view_metadata  # noqa: E402


SUITE_ID = {
    "libero_spatial": 1,
    "libero_object": 2,
    "libero_goal": 3,
    "libero_10": 4,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--suite", required=True, choices=sorted(SUITE_ID))
    p.add_argument("--output_dir", required=True)
    p.add_argument("--samples_per_episode", type=int, default=20)
    p.add_argument("--max_states_per_suite", type=int, default=None)
    p.add_argument("--skip_first_steps", type=int, default=0)
    p.add_argument("--skip_last_steps", type=int, default=0)
    p.add_argument("--shard_size", type=int, default=64)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def raw_to_policy_obs(payload: dict) -> dict:
    images = payload["images"]
    state = np.asarray(payload["state"], dtype=np.float32).reshape(-1)
    if state.size < 8:
        state = np.pad(state, (0, 8 - state.size))
    return {
        "observation/image": np.asarray(images[0]),
        "observation/wrist_image": np.asarray(images[1]),
        "observation/state": state[:8].astype(np.float32),
        "prompt": payload["instruction"],
    }


def main():
    args = parse_args()
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{out} exists and is non-empty; pass --overwrite")
    (out / "shards").mkdir(parents=True, exist_ok=True)

    cfg = _config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    model = policy._model
    dataset_name, ds_path, ds = iter_rlds_episodes(args.data_dir, args.suite)

    shard = []
    shard_infos = []
    rows = []
    t0 = time.time()

    def flush():
        nonlocal shard
        if not shard:
            return
        sid = len(shard_infos)
        name = f"shard_{sid:05d}.pt"
        torch.save({"schema_version": "pi05_rlds_feature_cache_v1", "records": shard}, out / "shards" / name)
        shard_infos.append({"file": name, "num_records": len(shard)})
        shard = []

    suite_base = SUITE_ID[args.suite] * 1_000_000_000
    count = 0
    for ep_idx, episode in enumerate(ds):
        steps = list(episode["steps"])
        for rank, step_idx in enumerate(sample_indices(len(steps), args.samples_per_episode, args.skip_first_steps, args.skip_last_steps)):
            if args.max_states_per_suite is not None and count >= args.max_states_per_suite:
                break
            payload = extract_step_payload(steps[int(step_idx)])
            if payload is None:
                continue
            raw_obs = raw_to_policy_obs(payload)
            sample = policy._input_transform(dict(raw_obs))
            batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], sample)
            obs = _model.Observation.from_dict(batched)
            prefix = embed_prefix_with_spans(model, obs)
            visual_idx = np.asarray(prefix.spans.visual_indices, dtype=np.int64)
            view_lengths = [end - start for start, end in prefix.spans.image_spans.values()]
            visual_valid_mask = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
            pos, cam = view_metadata(view_lengths)
            feat = np.asarray(jax.device_get(prefix.tokens[0, visual_idx, :]), dtype=np.float16)
            lang = None
            if prefix.spans.language_span is not None:
                s, e = prefix.spans.language_span
                lang = np.asarray(jax.device_get(prefix.tokens[0, s:e, :]), dtype=np.float32).mean(axis=0).astype(np.float16)
            dataset_index = int(suite_base + ep_idx * 10_000 + int(step_idx))
            meta = {
                "dataset_index": dataset_index,
                "suite": args.suite,
                "source_suite": args.suite,
                "source_type": "rlds_demo_episode",
                "dataset_name": dataset_name,
                "rlds_path": ds_path,
                "episode_index": int(ep_idx),
                "episode_id": int(ep_idx),
                "step_index": int(step_idx),
                "episode_num_steps": int(len(steps)),
                "sample_rank_in_episode": int(rank),
                "samples_per_episode": int(args.samples_per_episode),
                "instruction": payload["instruction"],
                "language_instruction": payload["instruction"],
                "num_visual_tokens": int(feat.shape[0]),
                "num_vis_tokens": int(feat.shape[0]),
                "num_valid_visual_tokens": int(visual_valid_mask.sum()),
                "view_lengths": [int(x) for x in view_lengths],
                "view_valid": [bool(np.asarray(jax.device_get(obs.image_masks[name]))[0]) for name in prefix.spans.image_spans],
                "visual_valid_mask": visual_valid_mask.astype(np.bool_),
                "prefix_len": int(prefix.spans.prefix_len),
                "image_names": ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"],
                "image_shapes": [list(np.asarray(payload["images"][0]).shape), list(np.asarray(payload["images"][1]).shape), list(np.asarray(payload["images"][0]).shape)],
                "image_sha1": [image_sha1(np.asarray(payload["images"][0])), image_sha1(np.asarray(payload["images"][1])), None],
                "image_storage": "none",
                "task_id": int(SUITE_ID[args.suite]),
                "action_seed": int(dataset_index % (2**31 - 1)),
                "checkpoint_path": args.checkpoint,
            }
            shard.append({
                "meta": meta,
                "token_feat": torch.from_numpy(feat),
                "instr_embed": torch.from_numpy(lang) if lang is not None else None,
                "pos": torch.from_numpy(pos.astype(np.float32)),
                "cam_id": torch.from_numpy(cam.astype(np.int64)),
                "valid_token_mask": torch.from_numpy(visual_valid_mask.astype(np.bool_)),
                "state": torch.from_numpy(np.asarray(sample["state"], dtype=np.float32)),
                "actions": torch.from_numpy(np.zeros((model.action_horizon, model.action_dim), dtype=np.float32)),
            })
            rows.append(meta)
            count += 1
            if len(shard) >= args.shard_size:
                flush()
            if count % 100 == 0:
                print(f"[RLDS_CACHE] {args.suite} {count}", flush=True)
        if args.max_states_per_suite is not None and count >= args.max_states_per_suite:
            break

    flush()
    index = {
        "schema_version": "pi05_rlds_feature_cache_v1",
        "suite": args.suite,
        "dataset_name": dataset_name,
        "rlds_path": ds_path,
        "num_records": len(rows),
        "samples_per_episode": int(args.samples_per_episode),
        "max_states_per_suite": args.max_states_per_suite,
        "shards": shard_infos,
        "created_at_unix": time.time(),
        "elapsed_s": time.time() - t0,
        "checkpoint": args.checkpoint,
    }
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[RLDS_CACHE_DONE] {args.suite} {len(rows)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
