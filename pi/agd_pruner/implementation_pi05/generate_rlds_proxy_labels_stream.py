#!/usr/bin/env python3
"""Stream PI0.5 RLDS frames into V1/V2-style label files.

This follows the OpenVLA-OFT ordering more closely than the cache-first path:
read modified LIBERO RLDS -> run the policy prefix encoder -> write label
records.  Gate/Risk feature caches can then be built as a later stage.
"""

from __future__ import annotations

import argparse
import json
import pickle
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

from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs  # noqa: E402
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
    p.add_argument("--v1_output_dir", required=True)
    p.add_argument("--v2_output_dir", required=True)
    p.add_argument("--cache_output_dir", default="")
    p.add_argument("--samples_per_episode", type=int, default=20)
    p.add_argument("--max_states_per_suite", type=int, default=None)
    p.add_argument("--skip_first_steps", type=int, default=0)
    p.add_argument("--skip_last_steps", type=int, default=0)
    p.add_argument("--image_storage", default="none", choices=["none"])
    p.add_argument("--shard_size", type=int, default=64)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def norm_scores(x):
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0)
    x -= float(x.min())
    if float(x.max()) > 1e-8:
        x /= float(x.max())
    sum_norm = x / max(float(x.sum()), 1e-8)
    log = np.log1p(x).astype(np.float32)
    log_sum_norm = log / max(float(log.sum()), 1e-8)
    max_norm = x / max(float(x.max()), 1e-8)
    return x.astype(np.float32), sum_norm.astype(np.float32), max_norm.astype(np.float32), log_sum_norm.astype(np.float32)


def make_record(meta: dict, raw: np.ndarray, label_version: str, objective: str, state: np.ndarray, action_shape: tuple[int, int]):
    raw01, sum_norm, max_norm, log_norm = norm_scores(raw)
    action = np.zeros(action_shape, dtype=np.float32)
    return {
        **meta,
        "schema_version": f"pi05_gradient_causal_{label_version}_rlds_proxy_stream",
        "source_type": meta.get("source_type", "rlds_demo_episode"),
        "source_suite": meta.get("suite"),
        "label_version": label_version,
        "label_type": "pi05_proxy_teacher_scores_streamed_from_rlds",
        "objective": objective,
        "objective_value": float(raw01.sum()),
        "causal_scores_raw": raw01,
        "causal_scores": raw01,
        "causal_scores_sum_norm": sum_norm,
        "causal_scores_max_norm": max_norm,
        "causal_scores_log1p_sum_norm": log_norm,
        "num_vis_tokens": int(raw01.size),
        "num_visual_tokens": int(raw01.size),
        "state": np.asarray(state, dtype=np.float32),
        "full_action": action,
        "teacher_action": action,
        "images": None,
        "gradient_target": "pi05_prefix_token_feature_proxy",
        "hidden_alignment": "openpi_pi05_prefix_tokens_before_gemma_llm",
        "success_assumption": "RLDS demonstration frame is treated as expert context.",
        "created_at_unix": time.time(),
    }


def write_suite(out_dir: Path, suite: str, rows: list[dict], args, dataset_name: str, ds_path: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"gradient_labels_{suite}.pkl").open("wb") as f:
        pickle.dump(rows, f, protocol=pickle.HIGHEST_PROTOCOL)
    summary = {
        "schema_version": "pi05_gradient_causal_rlds_proxy_stream_summary_v1",
        "suite": suite,
        "num_labels": len(rows),
        "num_records": len(rows),
        "dataset_name": dataset_name,
        "rlds_path": ds_path,
        "samples_per_episode": int(args.samples_per_episode),
        "max_states_per_suite": args.max_states_per_suite,
        "checkpoint": args.checkpoint,
        "label_type": rows[0].get("label_type") if rows else None,
        "created_at_unix": time.time(),
    }
    (out_dir / f"gradient_labels_{suite}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    args = parse_args()
    v1_out = Path(args.v1_output_dir)
    v2_out = Path(args.v2_output_dir)
    cache_out = Path(args.cache_output_dir) if args.cache_output_dir else None
    if not args.overwrite:
        for out in (v1_out, v2_out):
            if (out / f"gradient_labels_{args.suite}.pkl").exists():
                raise FileExistsError(f"{out}/gradient_labels_{args.suite}.pkl exists; pass --overwrite")
        if cache_out is not None and cache_out.exists() and any(cache_out.iterdir()):
            raise FileExistsError(f"{cache_out} exists and is non-empty; pass --overwrite")
    if cache_out is not None:
        (cache_out / "shards").mkdir(parents=True, exist_ok=True)

    cfg = _config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    model = policy._model
    dataset_name, ds_path, ds = iter_rlds_episodes(args.data_dir, args.suite)

    v1_rows: list[dict] = []
    v2_rows: list[dict] = []
    suite_base = SUITE_ID[args.suite] * 1_000_000_000
    count = 0
    t0 = time.time()
    shard = []
    shard_infos = []

    def flush_cache():
        nonlocal shard
        if cache_out is None or not shard:
            return
        sid = len(shard_infos)
        name = f"shard_{sid:05d}.pt"
        torch.save({"schema_version": "pi05_rlds_feature_cache_v1", "records": shard}, cache_out / "shards" / name)
        shard_infos.append({"file": name, "num_records": len(shard)})
        shard = []

    for ep_idx, episode in enumerate(ds):
        steps = list(episode["steps"])
        indices = sample_indices(len(steps), args.samples_per_episode, args.skip_first_steps, args.skip_last_steps)
        for rank, step_idx in enumerate(indices):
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
            feat = np.asarray(jax.device_get(prefix.tokens[0, visual_idx, :]), dtype=np.float32)
            visual_valid_mask = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
            lang = np.zeros((feat.shape[1],), dtype=np.float32)
            if prefix.spans.language_span is not None:
                s, e = prefix.spans.language_span
                lang = np.asarray(jax.device_get(prefix.tokens[0, s:e, :]), dtype=np.float32).mean(axis=0)

            view_lengths = [int(end - start) for start, end in prefix.spans.image_spans.values()]
            pos, cam = view_metadata(view_lengths)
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
                "view_lengths": view_lengths,
                "view_valid": [bool(np.asarray(jax.device_get(obs.image_masks[name]))[0]) for name in prefix.spans.image_spans],
                "visual_valid_mask": visual_valid_mask.astype(np.bool_),
                "num_valid_visual_tokens": int(visual_valid_mask.sum()),
                "prefix_len": int(prefix.spans.prefix_len),
                "image_names": ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"],
                "image_shapes": [list(np.asarray(payload["images"][0]).shape), list(np.asarray(payload["images"][1]).shape), list(np.asarray(payload["images"][0]).shape)],
                "image_sha1": [image_sha1(np.asarray(payload["images"][0])), image_sha1(np.asarray(payload["images"][1])), None],
                "image_storage": args.image_storage,
                "task_id": int(SUITE_ID[args.suite]),
                "action_seed": int(dataset_index % (2**31 - 1)),
                "checkpoint_path": args.checkpoint,
            }

            raw_v1 = np.linalg.norm(feat - feat.mean(axis=0, keepdims=True), axis=-1)
            denom = np.linalg.norm(feat, axis=-1) * max(float(np.linalg.norm(lang)), 1e-8)
            raw_v2 = np.maximum((feat @ lang[: feat.shape[1]]) / np.maximum(denom, 1e-8), 0.0)
            action_shape = (int(model.action_horizon), int(model.action_dim))
            state = np.asarray(sample["state"], dtype=np.float32)
            v1_rows.append(make_record(meta, raw_v1, "v1", "feature_self_action_proxy_norm", state, action_shape))
            v2_rows.append(make_record(meta, raw_v2, "v2", "expert_residual_text_action_proxy", state, action_shape))
            if cache_out is not None:
                shard.append({
                    "meta": meta,
                    "token_feat": torch.from_numpy(feat.astype(np.float16)),
                    "instr_embed": torch.from_numpy(lang.astype(np.float16)),
                    "pos": torch.from_numpy(pos.astype(np.float32)),
                    "cam_id": torch.from_numpy(cam.astype(np.int64)),
                    "valid_token_mask": torch.from_numpy(visual_valid_mask.astype(np.bool_)),
                    "state": torch.from_numpy(state.astype(np.float32)),
                    "actions": torch.from_numpy(np.zeros(action_shape, dtype=np.float32)),
                })
                if len(shard) >= int(args.shard_size):
                    flush_cache()
            count += 1
            if count % 100 == 0:
                print(f"[PI05_LABEL_STREAM] {args.suite} {count}", flush=True)
        if args.max_states_per_suite is not None and count >= args.max_states_per_suite:
            break

    write_suite(v1_out, args.suite, v1_rows, args, dataset_name, ds_path)
    write_suite(v2_out, args.suite, v2_rows, args, dataset_name, ds_path)
    flush_cache()
    if cache_out is not None:
        index = {
            "schema_version": "pi05_rlds_feature_cache_v1",
            "suite": args.suite,
            "dataset_name": dataset_name,
            "rlds_path": ds_path,
            "num_records": count,
            "samples_per_episode": int(args.samples_per_episode),
            "max_states_per_suite": args.max_states_per_suite,
            "shards": shard_infos,
            "created_at_unix": time.time(),
            "elapsed_s": time.time() - t0,
            "checkpoint": args.checkpoint,
            "generated_together_with_labels": True,
        }
        (cache_out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[PI05_LABEL_STREAM_DONE] {args.suite} {count} elapsed_s={time.time() - t0:.1f} "
        f"v1={v1_out} v2={v2_out} cache={cache_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
