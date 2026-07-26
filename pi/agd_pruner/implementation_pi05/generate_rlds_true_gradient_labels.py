#!/usr/bin/env python3
"""Resumable, true PI0.5 V1/V2 labels aligned with the FM action decoder."""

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

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "openpi" / "src", ROOT / "openvla-oft"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from causal_pruning.common.rlds_utils import extract_step_payload, image_sha1, iter_rlds_episodes, sample_indices, tensor_to_numpy  # noqa: E402
from openpi.models import model as model_lib  # noqa: E402
from openpi.policies import policy_config  # noqa: E402
from openpi.training import config as openpi_config  # noqa: E402
from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs  # noqa: E402
from code_for_analysis.pi05_pruning.offline_action_mse_true_causal import TrueGradientKernel  # noqa: E402
from code_for_analysis.pi05_pruning.openpi_adapter import embed_prefix_with_spans  # noqa: E402


SUITE_ID = {"libero_spatial": 1, "libero_object": 2, "libero_goal": 3, "libero_10": 4}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=sorted(SUITE_ID))
    parser.add_argument("--v1_output_dir", required=True)
    parser.add_argument("--v2_output_dir", required=True)
    parser.add_argument("--data_dir", default="data/modified_libero_rlds")
    parser.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    parser.add_argument("--samples_per_episode", type=int, default=20)
    parser.add_argument("--max_states_per_suite", type=int, default=None)
    parser.add_argument("--shard_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260620)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def normalize_scores(scores: np.ndarray, valid: np.ndarray) -> dict[str, np.ndarray]:
    values = np.asarray(scores, dtype=np.float32).reshape(-1).copy()
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    values[~valid] = 0.0
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    values = np.maximum(values, 0.0)
    total = float(values.sum())
    maximum = float(values.max())
    log_values = np.log1p(values)
    return {
        "raw": values,
        "sum_norm": values / max(total, 1e-12),
        "max_norm": values / max(maximum, 1e-12),
        "log1p_sum_norm": log_values / max(float(log_values.sum()), 1e-12),
    }


def action_stats() -> dict:
    path = Path("assets/pi05_libero/physical-intelligence/libero/norm_stats.json")
    return json.loads(path.read_text(encoding="utf-8"))["norm_stats"]["actions"]


def expert_chunk(steps, step_index: int, horizon: int, action_dim: int, stats: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.stack(
        [
            np.asarray(tensor_to_numpy(steps[min(step_index + offset, len(steps) - 1)]["action"]), dtype=np.float32).reshape(-1)[:7]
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


def record(meta: dict, scores: np.ndarray, valid: np.ndarray, *, version: str, objective: str, objective_value: float, expert_raw, expert_norm, expert_valid) -> dict:
    norms = normalize_scores(scores, valid)
    return {
        **meta,
        "schema_version": f"pi05_true_fm_gradient_{version}_rlds_v1",
        "label_version": version,
        "label_type": "pi05_true_flow_matching_gradient_prefix_embedding",
        "objective": objective,
        "objective_value": float(objective_value),
        "causal_scores_raw": norms["raw"],
        "causal_scores": norms["raw"],
        "causal_scores_sum_norm": norms["sum_norm"],
        "causal_scores_max_norm": norms["max_norm"],
        "causal_scores_log1p_sum_norm": norms["log1p_sum_norm"],
        "num_vis_tokens": int(scores.size),
        "num_visual_tokens": int(scores.size),
        "gradient_target": objective,
        "hidden_alignment": "openpi_pi05_visual_prefix_embeddings_before_gemma_llm",
        "expert_action_raw": expert_raw,
        "expert_action_norm": expert_norm,
        "expert_action_valid_mask": expert_valid,
        "created_at_unix": time.time(),
    }


def load_shards(pair_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(pair_dir.glob("shard_*.pkl")):
        with path.open("rb") as handle:
            rows.extend(pickle.load(handle))
    return rows


def atomic_pickle(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def main() -> None:
    args = parse_args()
    v1_dir, v2_dir = Path(args.v1_output_dir), Path(args.v2_output_dir)
    pair_dir = v1_dir / "_paired_shards" / args.suite
    pair_dir.mkdir(parents=True, exist_ok=True)
    existing = load_shards(pair_dir) if args.resume else []
    if existing and not args.resume:
        raise FileExistsError(f"{pair_dir} exists; pass --resume")
    completed = len(existing)
    progress_path = pair_dir / "progress.json"
    stats = action_stats()
    policy = policy_config.create_trained_policy(openpi_config.get_config("pi05_libero"), args.checkpoint)
    model = policy._model
    gradient_kernel = TrueGradientKernel(model)
    dataset_name, dataset_path, dataset = iter_rlds_episodes(args.data_dir, args.suite)
    pending: list[dict] = []
    valid_seen = 0
    started = time.time()
    suite_base = SUITE_ID[args.suite] * 1_000_000_000

    def flush() -> None:
        nonlocal pending
        if not pending:
            return
        shard_path = pair_dir / f"shard_{len(list(pair_dir.glob('shard_*.pkl'))):05d}.pkl"
        atomic_pickle(shard_path, pending)
        pending = []
        progress_path.write_text(json.dumps({"suite": args.suite, "completed": valid_seen, "elapsed_s": time.time() - started}, indent=2) + "\n", encoding="utf-8")

    for episode_index, episode in enumerate(dataset):
        steps = list(episode["steps"])
        for rank, step_index in enumerate(sample_indices(len(steps), args.samples_per_episode)):
            if args.max_states_per_suite is not None and valid_seen >= int(args.max_states_per_suite):
                break
            payload = extract_step_payload(steps[int(step_index)])
            if payload is None:
                continue
            if valid_seen < completed:
                valid_seen += 1
                continue
            dataset_index = int(suite_base + episode_index * 10_000 + int(step_index))
            sample = policy._input_transform(raw_to_policy_obs(payload))
            inputs = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], sample)
            observation = model_lib.Observation.from_dict(inputs)
            prefix = embed_prefix_with_spans(model, observation)
            visual_valid = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
            raw, normalized, action_valid = expert_chunk(steps, int(step_index), int(model.action_horizon), int(model.action_dim), stats)
            noise = jax.random.normal(jax.random.PRNGKey(args.seed + dataset_index), (1, model.action_horizon, model.action_dim))
            v1, v2, residual_error, score_meta = gradient_kernel.scores(observation, noise, normalized)
            meta = {
                "dataset_index": dataset_index,
                "suite": args.suite,
                "source_suite": args.suite,
                "source_type": "rlds_demo_episode",
                "dataset_name": dataset_name,
                "rlds_path": dataset_path,
                "episode_index": int(episode_index),
                "episode_id": int(episode_index),
                "step_index": int(step_index),
                "episode_num_steps": int(len(steps)),
                "sample_rank_in_episode": int(rank),
                "samples_per_episode": int(args.samples_per_episode),
                "instruction": payload["instruction"],
                "language_instruction": payload["instruction"],
                "state": np.asarray(sample["state"], dtype=np.float32),
                "visual_valid_mask": visual_valid,
                "num_valid_visual_tokens": int(visual_valid.sum()),
                "view_lengths": [256, 256, 256],
                "view_valid": [True, True, False],
                "image_sha1": [image_sha1(payload["images"][0]), image_sha1(payload["images"][1]), None],
                "task_id": int(SUITE_ID[args.suite]),
                "action_seed": int(dataset_index % (2**31 - 1)),
                "checkpoint_path": args.checkpoint,
                **score_meta,
            }
            pending.append(
                {
                    "v1": record(meta, v1, visual_valid, version="v1_self_action", objective="fm_self_action_energy", objective_value=float(np.sum(v1[visual_valid])), expert_raw=raw, expert_norm=normalized, expert_valid=action_valid),
                    "v2": record(meta, v2, visual_valid, version="v2_expert_residual", objective="fm_expert_residual_l2_mean", objective_value=residual_error, expert_raw=raw, expert_norm=normalized, expert_valid=action_valid),
                }
            )
            valid_seen += 1
            if len(pending) >= args.shard_size:
                flush()
            if valid_seen % 10 == 0:
                print(f"[PI05_TRUE_LABEL] {args.suite} {valid_seen} (+{completed} resumed) elapsed_s={time.time() - started:.1f}", flush=True)
        if args.max_states_per_suite is not None and valid_seen >= int(args.max_states_per_suite):
            break
    flush()
    pairs = load_shards(pair_dir)
    v1_rows, v2_rows = [pair["v1"] for pair in pairs], [pair["v2"] for pair in pairs]
    for out_dir, rows, version in ((v1_dir, v1_rows, "v1_self_action"), (v2_dir, v2_rows, "v2_expert_residual")):
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_pickle(out_dir / f"gradient_labels_{args.suite}.pkl", rows)
        (out_dir / f"gradient_labels_{args.suite}_summary.json").write_text(json.dumps({"schema_version": "pi05_true_fm_gradient_label_summary_v1", "suite": args.suite, "num_records": len(rows), "label_version": version, "label_type": "pi05_true_flow_matching_gradient_prefix_embedding", "samples_per_episode": args.samples_per_episode, "checkpoint": args.checkpoint}, indent=2) + "\n", encoding="utf-8")
    print(f"[PI05_TRUE_LABEL_DONE] {args.suite} {len(v1_rows)}", flush=True)


if __name__ == "__main__":
    main()
