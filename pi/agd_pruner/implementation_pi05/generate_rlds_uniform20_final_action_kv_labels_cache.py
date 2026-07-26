#!/usr/bin/env python3
"""Generate PI0.5 uniform-20 RLDS labels with full-denoising KV gradients.

This is the production counterpart of the original 34K uniform RLDS run:
each episode contributes uniformly sampled frames, but each label is now the
gradient of the final sampled action chunk through the complete denoising
trajectory.  The script also writes the feature-cache shards consumed by the
fast Gate training path.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "openpi" / "src", ROOT / "openvla-oft"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from causal_pruning.common.rlds_utils import (  # noqa: E402
    extract_step_payload,
    image_sha1,
    iter_rlds_episodes,
    sample_indices,
    tensor_to_numpy,
)
from openpi.models import model as model_lib  # noqa: E402
from openpi.policies import policy_config  # noqa: E402
from openpi.training import config as openpi_config  # noqa: E402

from code_for_analysis.pi05_pruning.benchmark_final_action_gradient_labels import (  # noqa: E402
    FinalActionGradientScorer,
)
from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs  # noqa: E402
from code_for_analysis.pi05_pruning.generate_stageaware_vjp_labels_cache import (  # noqa: E402
    feature_record,
    make_labels,
)
from code_for_analysis.pi05_pruning.openpi_adapter import embed_prefix_with_spans  # noqa: E402
from code_for_analysis.pi05_pruning.openpi_adapter import embed_prefix_with_spans_valid_images  # noqa: E402


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SUITE_ID = {"libero_spatial": 1, "libero_object": 2, "libero_goal": 3, "libero_10": 4}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["suite", "finalize", "summary"])
    p.add_argument("--suite", choices=SUITES)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--samples_per_episode", type=int, default=20)
    p.add_argument("--max_states_per_suite", type=int, default=0)
    p.add_argument("--skip_first_steps", type=int, default=0)
    p.add_argument("--skip_last_steps", type=int, default=0)
    p.add_argument("--shard_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=20260620)
    p.add_argument("--num_steps", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force_finalize", action="store_true")
    p.add_argument(
        "--fast_valid_views",
        action="store_true",
        help="Physically skip all-false image slots and batch active views in the prefix encoder.",
    )
    return p.parse_args()


def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_pickle(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def ensure_dirs(out: Path) -> None:
    for name in (
        "labels_shards",
        "feature_cache_shards",
        "summaries",
        "suite_done",
        "labels_v1",
        "labels_v2",
        "labels_v3mix",
        "feature_cache",
        "logs",
    ):
        (out / name).mkdir(parents=True, exist_ok=True)


def action_stats() -> dict:
    path = Path("assets/pi05_libero/physical-intelligence/libero/norm_stats.json")
    return json.loads(path.read_text(encoding="utf-8"))["norm_stats"]["actions"]


def expert_chunk(steps, step_index: int, horizon: int, action_dim: int, stats: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.stack(
        [
            np.asarray(tensor_to_numpy(steps[min(step_index + offset, len(steps) - 1)]["action"]), dtype=np.float32)
            .reshape(-1)[:7]
            for offset in range(horizon)
        ],
        axis=0,
    )
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    norm = (raw - mean) / (std + 1e-6)
    padded = np.pad(norm, ((0, 0), (0, action_dim - norm.shape[-1])))
    valid = np.asarray([float(step_index + offset < len(steps)) for offset in range(horizon)], dtype=np.float32)
    return raw, padded.astype(np.float32), valid


def make_meta(
    args: argparse.Namespace,
    *,
    dataset_name: str,
    dataset_path: str,
    suite: str,
    episode_index: int,
    step_index: int,
    rank: int,
    steps_len: int,
    payload: dict,
    sample: dict,
    prefix,
    score_meta: dict,
    dataset_index: int,
    noise_seed: int,
) -> dict:
    visual_valid = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
    view_lengths = [end - start for start, end in prefix.spans.image_spans.values()]
    return {
        "dataset_index": int(dataset_index),
        "suite": suite,
        "source_suite": suite,
        "source_type": "rlds_demo_episode_uniform20_final_action_kv",
        "dataset_name": dataset_name,
        "rlds_path": dataset_path,
        "episode_index": int(episode_index),
        "episode_id": int(episode_index),
        "step_index": int(step_index),
        "episode_num_steps": int(steps_len),
        "sample_rank_in_episode": int(rank),
        "samples_per_episode": int(args.samples_per_episode),
        "sampling_reason": "uniform20",
        "target_count": int(args.samples_per_episode),
        "actual_count": int(min(args.samples_per_episode, max(steps_len - args.skip_first_steps - args.skip_last_steps, 0))),
        "short_trajectory": bool(steps_len < args.samples_per_episode),
        "instruction": payload["instruction"],
        "language_instruction": payload["instruction"],
        "state": np.asarray(sample["state"], dtype=np.float32),
        "visual_valid_mask": visual_valid.astype(np.bool_),
        "num_valid_visual_tokens": int(visual_valid.sum()),
        "view_lengths": [int(x) for x in view_lengths],
        "view_valid": [bool(np.asarray(jax.device_get(prefix.mask[:, s:e])).any()) for s, e in prefix.spans.image_spans.values()],
        "image_sha1": [image_sha1(np.asarray(payload["images"][0])), image_sha1(np.asarray(payload["images"][1])), None],
        "task_id": int(SUITE_ID[suite]),
        "action_seed": int(noise_seed),
        "noise_seed": int(noise_seed),
        "checkpoint_path": args.checkpoint,
        "gradient_implementation": "final_action_full_denoising_kv_cache_reverse_vjp",
        "num_denoising_steps": int(args.num_steps),
        **score_meta,
    }


def flush_shard(out: Path, suite: str, local_shard_id: int, labels: list[dict], cache_records: list[dict]) -> dict:
    global_shard_id = SUITE_ID[suite] * 100_000 + int(local_shard_id)
    labels_path = out / "labels_shards" / f"labels_shard_{global_shard_id:05d}.pkl"
    cache_path = out / "feature_cache_shards" / f"shard_{global_shard_id:05d}.pt"
    atomic_pickle(labels_path, labels)
    tmp_cache = cache_path.with_suffix(cache_path.suffix + ".tmp")
    torch.save({"schema_version": "pi05_uniform20_final_action_kv_feature_cache_v1", "records": cache_records}, tmp_cache)
    tmp_cache.replace(cache_path)
    return {
        "suite": suite,
        "local_shard_id": int(local_shard_id),
        "global_shard_id": int(global_shard_id),
        "num_records": int(len(labels)),
        "labels_path": str(labels_path),
        "feature_cache_path": str(cache_path),
    }


def done_path(out: Path, suite: str) -> Path:
    return out / "suite_done" / f"{suite}.json"


def existing_suite_progress(out: Path, suite: str) -> tuple[int, int]:
    suite_id = int(SUITE_ID[suite])
    total = 0
    next_local_shard = 0
    for path in sorted((out / "labels_shards").glob("labels_shard_*.pkl")):
        try:
            shard_id = int(path.stem.rsplit("_", 1)[-1])
        except ValueError:
            continue
        if shard_id // 100_000 != suite_id:
            continue
        with path.open("rb") as handle:
            total += len(pickle.load(handle))
        next_local_shard = max(next_local_shard, shard_id - suite_id * 100_000 + 1)
    return int(total), int(next_local_shard)


def run_suite(args: argparse.Namespace) -> None:
    if args.suite is None:
        raise SystemExit("--suite is required for --mode suite")
    out = Path(args.output_dir)
    ensure_dirs(out)
    if done_path(out, args.suite).exists() and not args.resume:
        raise FileExistsError(f"{done_path(out, args.suite)} exists; pass --resume to skip completed suite")

    stats = action_stats()
    cfg = openpi_config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    model = policy._model
    scorer = FinalActionGradientScorer(model, num_steps=args.num_steps)
    dataset_name, dataset_path, dataset = iter_rlds_episodes(args.data_dir, args.suite)

    suite_base = SUITE_ID[args.suite] * 1_000_000_000
    labels: list[dict] = []
    cache_records: list[dict] = []
    shard_infos: list[dict] = []
    timing_rows: list[dict] = []
    local_shard_id = 0
    completed = 0
    started = time.time()
    max_states = int(args.max_states_per_suite or 0)

    existing_done = done_path(out, args.suite)
    skip_completed = 0
    if args.resume:
        if existing_done.exists():
            old = json.loads(existing_done.read_text(encoding="utf-8"))
            skip_completed = int(old.get("num_records", 0))
        else:
            skip_completed, local_shard_id = existing_suite_progress(out, args.suite)
            if skip_completed:
                print(
                    f"[UNIFORM20_KV_RESUME] {args.suite} skip_completed={skip_completed} "
                    f"next_local_shard={local_shard_id}",
                    flush=True,
                )

    def flush() -> None:
        nonlocal labels, cache_records, local_shard_id
        if not labels:
            return
        t0 = time.perf_counter()
        info = flush_shard(out, args.suite, local_shard_id, labels, cache_records)
        info["io_s"] = float(time.perf_counter() - t0)
        shard_infos.append(info)
        labels = []
        cache_records = []
        local_shard_id += 1

    for episode_index, episode in enumerate(dataset):
        steps = list(episode["steps"])
        picks = sample_indices(len(steps), args.samples_per_episode, args.skip_first_steps, args.skip_last_steps)
        for rank, step_index in enumerate(picks):
            if max_states and completed >= max_states:
                break
            payload = extract_step_payload(steps[int(step_index)])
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
            prefix = (
                embed_prefix_with_spans_valid_images(model, observation)
                if args.fast_valid_views
                else embed_prefix_with_spans(model, observation)
            )
            expert_raw, expert_norm, expert_valid = expert_chunk(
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
            if args.fast_valid_views:
                if valid.size != 512 or int(valid.sum()) != 512:
                    raise RuntimeError(f"expected two physically kept LIBERO views, got {int(valid.sum())}/{valid.size}")
            elif valid.size != 768 or int(valid.sum()) != 512 or bool(valid[512:].any()):
                raise RuntimeError(f"expected two valid LIBERO views, got {int(valid.sum())}/{valid.size}")

            meta = make_meta(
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
            meta["self_gradient_sum"] = score["grad_self_sum"]
            meta["residual_gradient_sum"] = score["grad_res_sum"]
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
            timing_rows.append(
                {
                    "suite": args.suite,
                    "episode_index": int(episode_index),
                    "step_index": int(step_index),
                    "dataset_index": int(dataset_index),
                    "gradient_s": float(gradient_s),
                    "elapsed_s": float(elapsed_s),
                    "self_loss": float(score["self_loss"]),
                    "res_loss": float(score["res_loss"]),
                    "grad_self_sum": float(score["grad_self_sum"]),
                    "grad_res_sum": float(score["grad_res_sum"]),
                }
            )
            completed += 1
            if len(labels) >= int(args.shard_size):
                flush()
            if completed % 50 == 0:
                print(
                    f"[UNIFORM20_KV] {args.suite} n={completed} "
                    f"grad={gradient_s:.2f}s elapsed={elapsed_s:.2f}s total_h={(time.time()-started)/3600:.2f}",
                    flush=True,
                )
        if max_states and completed >= max_states:
            break

    flush()
    summary = {
        "schema_version": "pi05_uniform20_final_action_kv_suite_summary_v1",
        "suite": args.suite,
        "num_records": int(completed),
        "samples_per_episode": int(args.samples_per_episode),
        "num_steps": int(args.num_steps),
        "fast_valid_views": bool(args.fast_valid_views),
        "elapsed_s": float(time.time() - started),
        "mean_elapsed_s": float(np.mean([r["elapsed_s"] for r in timing_rows])) if timing_rows else None,
        "mean_gradient_s": float(np.mean([r["gradient_s"] for r in timing_rows])) if timing_rows else None,
        "shards": shard_infos,
    }
    atomic_json(out / "summaries" / f"summary_{args.suite}.json", summary)
    atomic_json(done_path(out, args.suite), summary)
    print(f"[UNIFORM20_KV_DONE] {args.suite} {completed} -> {out}", flush=True)


def finalize(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    ensure_dirs(out)
    missing = [suite for suite in SUITES if not done_path(out, suite).exists()]
    if missing and not args.force_finalize:
        raise RuntimeError(f"missing suite_done files: {missing}")

    labels_by_version: dict[str, list[dict]] = {"v1": [], "v2": [], "v3mix": []}
    by_suite: dict[str, dict[str, list[dict]]] = {v: defaultdict(list) for v in labels_by_version}
    for path in sorted((out / "labels_shards").glob("labels_shard_*.pkl")):
        rows = pickle.load(path.open("rb"))
        for item in rows:
            for version in labels_by_version:
                row = item[version]
                labels_by_version[version].append(row)
                by_suite[version][str(row["suite"])].append(row)

    for version, rows in labels_by_version.items():
        label_dir = out / f"labels_{version}"
        label_dir.mkdir(parents=True, exist_ok=True)
        rows = sorted(rows, key=lambda r: int(r["dataset_index"]))
        atomic_pickle(label_dir / "gradient_labels_all.pkl", rows)
        for suite in SUITES:
            suite_rows = sorted(by_suite[version][suite], key=lambda r: int(r["dataset_index"]))
            atomic_pickle(label_dir / f"gradient_labels_{suite}.pkl", suite_rows)
            atomic_json(
                label_dir / f"gradient_labels_{suite}_summary.json",
                {
                    "schema_version": "pi05_uniform20_final_action_kv_label_summary_v1",
                    "suite": suite,
                    "label_version": version,
                    "num_records": len(suite_rows),
                    "samples_per_episode": int(args.samples_per_episode),
                    "num_steps": int(args.num_steps),
                    "gradient_method": "final_action_full_denoising_kv_cache_reverse_vjp",
                },
            )
        atomic_json(
            label_dir / "summary.json",
            {
                "schema_version": "pi05_uniform20_final_action_kv_label_summary_v1",
                "label_version": version,
                "num_records": len(rows),
                "suite_counts": {suite: len(by_suite[version][suite]) for suite in SUITES},
                "samples_per_episode": int(args.samples_per_episode),
                "num_steps": int(args.num_steps),
                "gradient_method": "final_action_full_denoising_kv_cache_reverse_vjp",
            },
        )

    cache_dir = out / "feature_cache"
    (cache_dir / "shards").mkdir(parents=True, exist_ok=True)
    shard_infos = []
    for src in sorted((out / "feature_cache_shards").glob("shard_*.pt")):
        dst = cache_dir / "shards" / src.name
        if not dst.exists():
            os.link(src, dst)
        payload = torch.load(src, map_location="cpu", weights_only=False)
        n = int(len(payload["records"]))
        shard_infos.append({"file": src.name, "num_records": n, "num_samples": n})
    atomic_json(
        cache_dir / "index.json",
        {
            "schema_version": "pi05_uniform20_final_action_kv_feature_cache_v1",
            "num_records": int(sum(x["num_records"] for x in shard_infos)),
            "num_samples": int(sum(x["num_records"] for x in shard_infos)),
            "num_shards": len(shard_infos),
            "shards": shard_infos,
            "label_dirs": {version: str(out / f"labels_{version}") for version in labels_by_version},
            "created_at_unix": time.time(),
        },
    )
    summary(args)
    print(f"[UNIFORM20_KV_FINALIZE_DONE] {out}", flush=True)


def summary(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    ensure_dirs(out)
    suite_rows = []
    for suite in SUITES:
        path = done_path(out, suite)
        if path.exists():
            suite_rows.append(json.loads(path.read_text(encoding="utf-8")))
    result = {
        "schema_version": "pi05_uniform20_final_action_kv_generation_summary_v1",
        "output_dir": str(out),
        "done_suites": [row["suite"] for row in suite_rows],
        "missing_suites": [suite for suite in SUITES if suite not in {row["suite"] for row in suite_rows}],
        "done_frames": int(sum(row.get("num_records", 0) for row in suite_rows)),
        "suite_frames": {row["suite"]: int(row.get("num_records", 0)) for row in suite_rows},
        "avg_elapsed_s_per_frame": float(
            np.average(
                [row["mean_elapsed_s"] for row in suite_rows if row.get("mean_elapsed_s") is not None],
                weights=[row["num_records"] for row in suite_rows if row.get("mean_elapsed_s") is not None],
            )
        )
        if suite_rows and any(row.get("mean_elapsed_s") is not None for row in suite_rows)
        else None,
        "num_steps": int(args.num_steps),
        "samples_per_episode": int(args.samples_per_episode),
        "pass": len(suite_rows) == len(SUITES),
    }
    atomic_json(out / "global_summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    if args.mode == "suite":
        run_suite(args)
    elif args.mode == "finalize":
        finalize(args)
    elif args.mode == "summary":
        summary(args)


if __name__ == "__main__":
    main()
