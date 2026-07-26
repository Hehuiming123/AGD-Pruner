#!/usr/bin/env python3
"""Generate PI0.5 clean512 stage-aware labels with full-denoising gradients.

This is a non-destructive companion to the uniform20 clean512 generator.  It
keeps the fast valid-view path, but samples frames with the same stage-aware
recipe used by the earlier 54K run: uniform frames plus action-change,
gripper-change, direction-change, and trajectory-tail key frames.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from code_for_analysis.pi05_pruning import generate_rlds_uniform20_final_action_kv_labels_cache as base
from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs
from code_for_analysis.pi05_pruning.generate_stageaware_vjp_labels_cache import feature_record, make_labels
from code_for_analysis.pi05_pruning.openpi_adapter import embed_prefix_with_spans_valid_images
from code_for_analysis.pi05_pruning.benchmark_final_action_gradient_labels import FinalActionGradientScorer
from openpi.models import model as model_lib
from openpi.policies import policy_config
from openpi.training import config as openpi_config


EVENT_CONFIGS = {
    "libero_spatial": {"uniform": 20, "n_action": 2, "n_gripper": 2, "n_dir": 1, "n_tail": 0},
    "libero_object": {"uniform": 20, "n_action": 2, "n_gripper": 2, "n_dir": 1, "n_tail": 0},
    "libero_goal": {"uniform": 20, "n_action": 3, "n_gripper": 3, "n_dir": 1, "n_tail": 3},
    "libero_10": {"uniform": 30, "n_action": 6, "n_gripper": 5, "n_dir": 3, "n_tail": 6},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["suite", "finalize", "summary"])
    p.add_argument("--suite", choices=base.SUITES)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--max_states_per_suite", type=int, default=0)
    p.add_argument("--shard_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=20260620)
    p.add_argument("--num_steps", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force_finalize", action="store_true")
    return p.parse_args()


def _actions_from_steps(steps) -> np.ndarray:
    vals = []
    for step in steps:
        try:
            vals.append(np.asarray(base.tensor_to_numpy(step["action"]), dtype=np.float32).reshape(-1)[:7])
        except Exception:
            vals.append(np.zeros(7, dtype=np.float32))
    return np.stack(vals, axis=0) if vals else np.zeros((0, 7), dtype=np.float32)


def _action_change(actions: np.ndarray) -> np.ndarray:
    if actions.ndim != 2 or actions.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    return np.linalg.norm(np.diff(actions[:, :6], axis=0, prepend=actions[:1, :6]), axis=-1)


def _gripper_change(actions: np.ndarray) -> np.ndarray:
    if actions.ndim != 2 or actions.shape[-1] < 7:
        return np.zeros(actions.shape[0], dtype=np.float32)
    return np.abs(np.diff(actions[:, -1], prepend=actions[:1, -1]))


def _direction_change(actions: np.ndarray) -> np.ndarray:
    if actions.ndim != 2 or actions.shape[-1] < 6:
        return np.zeros(actions.shape[0], dtype=np.float32)
    vec = actions[:, :6] + 1e-8
    vec = vec / np.maximum(np.linalg.norm(vec, axis=-1, keepdims=True), 1e-8)
    prev = np.roll(vec, 1, axis=0)
    prev[0] = vec[0]
    return 1.0 - np.sum(vec * prev, axis=-1)


def stageaware_frames(steps, suite: str) -> list[tuple[int, str]]:
    cfg = EVENT_CONFIGS[suite]
    actions = _actions_from_steps(steps)
    total = int(actions.shape[0])
    if total <= 0:
        return []
    target = int(cfg["uniform"] + sum(v for k, v in cfg.items() if k.startswith("n_")))
    uniform = set(int(i) for i in base.sample_indices(total, int(cfg["uniform"]), 0, 0))
    events: dict[int, str] = {}
    for key, fn, name in (
        ("n_action", _action_change, "action_change"),
        ("n_gripper", _gripper_change, "gripper_change"),
        ("n_dir", _direction_change, "direction_change"),
    ):
        count = int(cfg.get(key, 0))
        if count <= 0:
            continue
        scores = fn(actions)
        for idx in np.argsort(scores)[::-1][: max(count * 3, count)]:
            events.setdefault(int(idx), name)
    tail = int(cfg.get("n_tail", 0))
    if tail > 0:
        for idx in np.linspace(int(total * 0.7), total - 1, max(tail * 2, tail), dtype=int):
            events.setdefault(int(idx), "tail")
    expanded: dict[int, str] = {}
    for idx, reason in sorted(events.items()):
        for delta in (-1, 0, 1):
            j = idx + delta
            if 0 <= j < total:
                expanded.setdefault(int(j), reason)
    candidates = sorted(uniform | set(expanded))
    if len(candidates) > target:
        kept: set[int] = set()
        per_bucket = max(1, target // 5)
        for bucket in np.array_split(np.arange(total), 5):
            local = [(int(i), i in uniform, expanded.get(int(i), "")) for i in candidates if int(bucket[0]) <= i <= int(bucket[-1])]
            local.sort(key=lambda x: (not x[1], x[2] == ""))
            kept.update(i for i, _, _ in local[:per_bucket])
        candidates = sorted(kept)[:target]
    used = set(candidates)
    if len(candidates) < target and total >= target:
        for fn, name in ((_action_change, "backfill_action"), (_gripper_change, "backfill_gripper"), (_direction_change, "backfill_direction")):
            if len(candidates) >= target:
                break
            for idx in np.argsort(fn(actions))[::-1]:
                idx = int(idx)
                if idx not in used:
                    candidates.append(idx)
                    used.add(idx)
                    if len(candidates) >= target:
                        break
        for idx in np.linspace(0, total - 1, target, dtype=int):
            if len(candidates) >= target:
                break
            idx = int(idx)
            if idx not in used:
                candidates.append(idx)
                used.add(idx)
    result = []
    for idx in sorted(candidates)[:target]:
        reason = "uniform" if idx in uniform else expanded.get(idx, "backfill")
        result.append((int(idx), reason))
    return result


def run_suite(args: argparse.Namespace) -> None:
    if args.suite is None:
        raise SystemExit("--suite is required for --mode suite")
    args.fast_valid_views = True
    args.skip_first_steps = 0
    args.skip_last_steps = 0
    out = Path(args.output_dir)
    base.ensure_dirs(out)
    if base.done_path(out, args.suite).exists() and not args.resume:
        raise FileExistsError(f"{base.done_path(out, args.suite)} exists; pass --resume")

    stats = base.action_stats()
    cfg = openpi_config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    model = policy._model
    scorer = FinalActionGradientScorer(model, num_steps=args.num_steps)
    dataset_name, dataset_path, dataset = base.iter_rlds_episodes(args.data_dir, args.suite)

    suite_base = base.SUITE_ID[args.suite] * 1_000_000_000
    labels, cache_records, shard_infos, timing_rows = [], [], [], []
    local_shard_id = 0
    completed = 0
    started = time.time()
    max_states = int(args.max_states_per_suite or 0)
    skip_completed = 0
    if args.resume:
        if base.done_path(out, args.suite).exists():
            old = json.loads(base.done_path(out, args.suite).read_text(encoding="utf-8"))
            skip_completed = int(old.get("num_records", 0))
        else:
            skip_completed, local_shard_id = base.existing_suite_progress(out, args.suite)

    def flush() -> None:
        nonlocal labels, cache_records, local_shard_id
        if not labels:
            return
        t0 = time.perf_counter()
        info = base.flush_shard(out, args.suite, local_shard_id, labels, cache_records)
        info["io_s"] = float(time.perf_counter() - t0)
        shard_infos.append(info)
        labels, cache_records = [], []
        local_shard_id += 1

    for episode_index, episode in enumerate(dataset):
        steps = list(episode["steps"])
        picks = stageaware_frames(steps, args.suite)
        args.samples_per_episode = int(len(picks))
        for rank, (step_index, reason) in enumerate(picks):
            if max_states and completed >= max_states:
                break
            payload = base.extract_step_payload(steps[int(step_index)])
            if payload is None:
                continue
            if completed < skip_completed:
                completed += 1
                continue

            sample_t0 = time.perf_counter()
            dataset_index = int(suite_base + episode_index * 10_000 + int(step_index))
            noise_seed = int((int(args.seed) + dataset_index) % (2**31 - 1))
            raw_obs = raw_to_policy_obs(payload)
            sample = policy._input_transform(dict(raw_obs))
            batched = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], sample)
            observation_raw = model_lib.Observation.from_dict(batched)
            observation = model_lib.preprocess_observation(None, observation_raw, train=False)
            prefix = embed_prefix_with_spans_valid_images(model, observation)
            expert_raw, expert_norm, expert_valid = base.expert_chunk(
                steps, int(step_index), int(model.action_horizon), int(model.action_dim), stats
            )
            noise = jax.random.normal(
                jax.random.key(noise_seed),
                (1, int(model.action_horizon), int(model.action_dim)),
            )

            grad_t0 = time.perf_counter()
            score = scorer.scores(observation, prefix, noise, expert_norm, expert_valid)
            gradient_s = time.perf_counter() - grad_t0
            if score["grad_self_sum"] <= 0.0 or score["grad_res_sum"] <= 0.0:
                raise RuntimeError(f"zero gradient at {args.suite} ep={episode_index} step={step_index}")
            valid = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
            if valid.size != 512 or int(valid.sum()) != 512:
                raise RuntimeError(f"expected clean512 valid tokens, got {int(valid.sum())}/{valid.size}")

            meta = base.make_meta(
                args,
                dataset_name=dataset_name,
                dataset_path=dataset_path,
                suite=args.suite,
                episode_index=episode_index,
                step_index=int(step_index),
                rank=rank,
                steps_len=len(steps),
                payload=payload,
                sample=sample,
                prefix=prefix,
                score_meta=score["score_meta"],
                dataset_index=dataset_index,
                noise_seed=noise_seed,
            )
            meta.update(
                {
                    "source_type": "rlds_demo_episode_stageaware_final_action_kv_clean512",
                    "sampling_reason": str(reason),
                    "target_count": int(EVENT_CONFIGS[args.suite]["uniform"] + sum(v for k, v in EVENT_CONFIGS[args.suite].items() if k.startswith("n_"))),
                    "actual_count": int(len(picks)),
                    "samples_per_episode": int(len(picks)),
                    "stageaware_event_config": EVENT_CONFIGS[args.suite],
                    "self_gradient_sum": score["grad_self_sum"],
                    "residual_gradient_sum": score["grad_res_sum"],
                }
            )
            label_rows = make_labels(
                meta,
                score["self_scores"],
                score["res_scores"],
                score["self_loss"],
                score["res_loss"],
                expert_raw,
                expert_norm,
                expert_valid,
            )
            labels.append(label_rows)
            cache_records.append(feature_record(meta, prefix, sample, expert_norm))
            elapsed_s = time.perf_counter() - sample_t0
            timing_rows.append({"gradient_s": float(gradient_s), "elapsed_s": float(elapsed_s), "sampling_reason": str(reason)})
            completed += 1
            if len(labels) >= int(args.shard_size):
                flush()
            if completed % 50 == 0:
                print(
                    f"[STAGEAWARE_KV] {args.suite} n={completed} grad={gradient_s:.2f}s "
                    f"elapsed={elapsed_s:.2f}s total_h={(time.time()-started)/3600:.2f}",
                    flush=True,
                )
        if max_states and completed >= max_states:
            break

    flush()
    summary = {
        "schema_version": "pi05_stageaware_final_action_kv_clean512_suite_summary_v1",
        "suite": args.suite,
        "num_records": int(completed),
        "target_quota": int(args.max_states_per_suite or 0),
        "event_config": EVENT_CONFIGS[args.suite],
        "num_steps": int(args.num_steps),
        "fast_valid_views": True,
        "elapsed_s": float(time.time() - started),
        "mean_elapsed_s": float(np.mean([r["elapsed_s"] for r in timing_rows])) if timing_rows else None,
        "mean_gradient_s": float(np.mean([r["gradient_s"] for r in timing_rows])) if timing_rows else None,
        "reason_counts": {k: int(sum(1 for r in timing_rows if r["sampling_reason"] == k)) for k in sorted({r["sampling_reason"] for r in timing_rows})},
        "shards": shard_infos,
    }
    base.atomic_json(out / "summaries" / f"summary_{args.suite}.json", summary)
    base.atomic_json(base.done_path(out, args.suite), summary)
    print(f"[STAGEAWARE_KV_DONE] {args.suite} {completed} -> {out}", flush=True)


def main() -> None:
    args = parse_args()
    if args.mode == "suite":
        run_suite(args)
    elif args.mode == "finalize":
        args.fast_valid_views = True
        args.samples_per_episode = 0
        base.finalize(args)
    elif args.mode == "summary":
        args.fast_valid_views = True
        args.samples_per_episode = 0
        base.summary(args)


if __name__ == "__main__":
    main()
