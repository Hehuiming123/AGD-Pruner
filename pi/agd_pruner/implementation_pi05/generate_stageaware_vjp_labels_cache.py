#!/usr/bin/env python3
"""PI0.5 stage-aware VJP label generation with fused feature cache.

Production mode reads the verified stage-aware obs_shard_*.pkl files plus the
small action sidecars.  It never reads RLDS.  Workers dynamically claim global
shards, so libero_10 does not become the long pole.

Outputs are intentionally shard-first and resumable:

  labels_shards/labels_shard_XXXXX.pkl
  feature_cache_shards/shard_XXXXX.pt
  summaries/summary_shard_XXXXX.json
  done/done_shard_XXXXX.json

After all shards finish, run ``--finalize`` to build:

  labels_v1/gradient_labels_all.pkl
  labels_v2/gradient_labels_all.pkl
  labels_v3mix/gradient_labels_all.pkl
  feature_cache/index.json + feature_cache/shards/*.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "openpi" / "src", ROOT / "openvla-oft"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from causal_pruning.common.rlds_utils import image_sha1  # noqa: E402
from openpi.models import model as model_lib  # noqa: E402
from openpi.policies import policy_config  # noqa: E402
from openpi.training import config as openpi_config  # noqa: E402

from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs  # noqa: E402
from code_for_analysis.pi05_pruning.generate_rlds_true_gradient_labels import normalize_scores, record  # noqa: E402
from code_for_analysis.pi05_pruning.offline_action_mse_true_causal import TrueGradientKernel, _linen_variables  # noqa: E402
from code_for_analysis.pi05_pruning.openpi_adapter import embed_prefix_with_spans, make_attn_mask  # noqa: E402
from code_for_analysis.pi05_pruning.token_selectors import view_metadata  # noqa: E402

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SUITE_ID = {"libero_spatial": 1, "libero_object": 2, "libero_goal": 3, "libero_10": 4}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--obs_root", default=f"{ROOT}/outputs/pi05_pruning/cache_pi05_stageaware")
    p.add_argument("--action_root", required=True, help="Directory containing action_sidecars/{suite}/action_shard_*.pkl")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--mode", choices=["prepare", "worker", "sanity", "benchmark", "finalize", "summary"], required=True)
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--max_frames", type=int, default=0, help="sanity/benchmark frame cap")
    p.add_argument("--sanity_topk", default="0.1,0.3,0.5,0.7", help="keep ratios compared against jacrev")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_pickle(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def rank_norm(scores: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros_like(scores, dtype=np.float32)
    idx = np.where(valid)[0]
    if idx.size <= 1:
        return out
    values = np.nan_to_num(scores[idx].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    order = np.argsort(np.argsort(values, kind="stable")).astype(np.float32)
    out[idx] = order / max(float(order.max()), 1.0)
    return out


class TrueGradientKernelVJP:
    """VJP version of TrueGradientKernel with the same objectives and t=0.3."""

    def __init__(self, model):
        self.model = model
        self.variables = _linen_variables(model.PaliGemma.llm)
        self.action_kernel = jnp.asarray(model.action_out_proj.kernel.value)
        self.action_bias = jnp.asarray(model.action_out_proj.bias.value)
        module = model.PaliGemma.llm.module
        horizon = int(model.action_horizon)

        def objectives(variables, prefix_tokens, suffix_tokens, positions, attention_mask, adarms_cond, expert_velocity, kernel, bias):
            outputs, _ = module.apply(
                variables,
                [prefix_tokens, suffix_tokens],
                positions=positions,
                mask=attention_mask,
                adarms_cond=[None, adarms_cond],
            )
            action_hidden = outputs[1][:, -horizon:]
            velocity = jnp.einsum("btd,df->btf", action_hidden, kernel) + bias
            return jnp.stack((jnp.mean(jnp.square(velocity)), jnp.mean(jnp.square(velocity - expert_velocity))))

        self._objectives = jax.jit(objectives)

        @jax.jit
        def vjp_scores(variables, prefix_tokens, suffix_tokens, positions, attention_mask, adarms_cond, expert_velocity, kernel, bias, visual_indices):
            values, pullback = jax.vjp(
                objectives,
                variables,
                prefix_tokens,
                suffix_tokens,
                positions,
                attention_mask,
                adarms_cond,
                expert_velocity,
                kernel,
                bias,
            )
            _, g1, _, _, _, _, _, _, _ = pullback(jnp.asarray([1.0, 0.0], dtype=jnp.float32))
            _, g2, _, _, _, _, _, _, _ = pullback(jnp.asarray([0.0, 1.0], dtype=jnp.float32))
            g1v = g1[0, visual_indices, :].astype(jnp.float32)
            g2v = g2[0, visual_indices, :].astype(jnp.float32)
            # Match the jacrev label magnitude convention: L2 norm, not squared L2.
            v1 = jnp.sqrt(jnp.sum(g1v * g1v, axis=-1) + 1e-20)
            v2 = jnp.sqrt(jnp.sum(g2v * g2v, axis=-1) + 1e-20)
            return v1, v2, values

        self._vjp_scores = vjp_scores

    def scores(self, observation, noise, expert_actions, *, return_prefix: bool = False):
        observation = model_lib.preprocess_observation(None, observation, train=False)
        prefix = embed_prefix_with_spans(self.model, observation)
        visual_indices = np.asarray(prefix.spans.visual_indices, dtype=np.int64)
        valid = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
        if int(valid.sum()) != 512 or valid.size != 768 or valid[512:].any():
            raise RuntimeError(f"expected exactly two valid 256-token LIBERO views, got {valid.sum()}/{valid.size}")
        time_value = jnp.full((observation.state.shape[0],), 0.3, dtype=jnp.float32)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.model.embed_suffix(observation, noise, time_value)
        input_mask = jnp.concatenate([prefix.mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix.ar_mask, suffix_ar_mask], axis=0)
        attention_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        expert_velocity = noise - jnp.asarray(expert_actions, dtype=noise.dtype)[None, ...]
        v1, v2, objective_values = self._vjp_scores(
            self.variables,
            prefix.tokens,
            suffix_tokens,
            positions,
            attention_mask,
            adarms_cond,
            expert_velocity,
            self.action_kernel,
            self.action_bias,
            jnp.asarray(visual_indices, dtype=jnp.int32),
        )
        v1n = np.array(jax.device_get(v1), dtype=np.float32, copy=True)
        v2n = np.array(jax.device_get(v2), dtype=np.float32, copy=True)
        v1n[~valid] = -np.inf
        v2n[~valid] = -np.inf
        values = np.asarray(jax.device_get(objective_values), dtype=np.float32)
        info = {
            "num_visual_tokens": int(valid.size),
            "num_valid_visual_tokens": int(valid.sum()),
            "valid_tokens_per_view": [int(valid[:256].sum()), int(valid[256:512].sum()), int(valid[512:].sum())],
            "prefix_len": int(prefix.spans.prefix_len),
        }
        if return_prefix:
            return v1n, v2n, float(values[0]), float(values[1]), info, prefix
        return v1n, v2n, float(values[0]), float(values[1]), info


def ensure_dirs(out: Path) -> None:
    for name in ("work", "claims", "done", "errors", "labels_shards", "feature_cache_shards", "summaries", "logs"):
        (out / name).mkdir(parents=True, exist_ok=True)


def prepare_work(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    ensure_dirs(out)
    work_manifest = out / "work_manifest.jsonl"
    if work_manifest.exists() and not args.force:
        print(f"[PREPARE] reuse existing {work_manifest}", flush=True)
        return
    rows = []
    sid = 0
    for suite in SUITES:
        obs_files = sorted((Path(args.obs_root) / suite).glob("obs_shard_*.pkl"))
        action_files = sorted((Path(args.action_root) / "action_sidecars" / suite).glob("action_shard_*.pkl"))
        if len(obs_files) != len(action_files):
            raise RuntimeError(f"{suite}: obs/action shard mismatch {len(obs_files)} vs {len(action_files)}")
        for oi, ai in zip(obs_files, action_files):
            with oi.open("rb") as f:
                on = len(pickle.load(f))
            with ai.open("rb") as f:
                an = len(pickle.load(f))
            if on != an:
                raise RuntimeError(f"{suite}: count mismatch {oi.name}={on}, {ai.name}={an}")
            rows.append({"shard_id": sid, "suite": suite, "obs_path": str(oi), "action_path": str(ai), "num_frames": on})
            sid += 1
    tmp = work_manifest.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    tmp.replace(work_manifest)
    atomic_json(out / "prepare_summary.json", {
        "schema_version": "pi05_stageaware_vjp_work_manifest_v1",
        "num_shards": len(rows),
        "num_frames": int(sum(r["num_frames"] for r in rows)),
        "suites": {s: int(sum(r["num_frames"] for r in rows if r["suite"] == s)) for s in SUITES},
    })
    print(f"[PREPARE_DONE] {len(rows)} shards, {sum(r['num_frames'] for r in rows)} frames -> {work_manifest}", flush=True)


def load_work(out: Path) -> list[dict]:
    path = out / "work_manifest.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run --mode prepare")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def claim_next(out: Path, work: list[dict], worker_id: int) -> dict | None:
    for row in work:
        sid = int(row["shard_id"])
        if (out / "done" / f"done_shard_{sid:05d}.json").exists():
            continue
        if (out / "errors" / f"error_shard_{sid:05d}.json").exists():
            continue
        claim = out / "claims" / f"claim_shard_{sid:05d}.json"
        try:
            fd = os.open(str(claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w") as f:
            json.dump({"worker_id": worker_id, "pid": os.getpid(), "claimed_at": time.time(), **row}, f, indent=2)
        return row
    return None


def obs_from_record(policy, obs_record: dict):
    obs_dict = {
        "observation/image": np.asarray(obs_record["images"][0], dtype=np.uint8),
        "observation/wrist_image": np.asarray(obs_record["images"][1], dtype=np.uint8),
        "observation/state": np.asarray(obs_record["state"], dtype=np.float32)[:8],
        "prompt": obs_record.get("instruction", "perform the task"),
    }
    sample = policy._input_transform(dict(obs_dict))
    batched = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], sample)
    return model_lib.Observation.from_dict(batched), sample, obs_dict


def make_common_meta(args, obs_record: dict, action_record: dict, prefix, sample, score_meta: dict) -> dict:
    visual_valid = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
    view_lengths = [end - start for start, end in prefix.spans.image_spans.values()]
    dataset_index = int(action_record["dataset_index"])
    return {
        "dataset_index": dataset_index,
        "suite": action_record["suite"],
        "source_suite": action_record["suite"],
        "source_type": "rlds_demo_episode",
        "dataset_name": action_record["dataset_name"],
        "rlds_path": action_record["rlds_path"],
        "episode_index": int(action_record["episode_index"]),
        "episode_id": int(action_record["episode_id"]),
        "step_index": int(action_record["step_index"]),
        "episode_num_steps": int(action_record["episode_num_steps"]),
        "sample_rank_in_episode": int(action_record.get("sample_rank_in_episode", 0)),
        "samples_per_episode": int(action_record.get("target_count", 0)),
        "sampling_reason": action_record.get("sampling_reason", obs_record.get("sampling_reason", "unknown")),
        "target_count": int(action_record.get("target_count", 0)),
        "actual_count": int(action_record.get("actual_count", 0)),
        "short_trajectory": bool(action_record.get("short_trajectory", False)),
        "instruction": obs_record.get("instruction", "perform the task"),
        "language_instruction": obs_record.get("instruction", "perform the task"),
        "state": np.asarray(sample["state"], dtype=np.float32),
        "visual_valid_mask": visual_valid.astype(np.bool_),
        "num_valid_visual_tokens": int(visual_valid.sum()),
        "view_lengths": [int(x) for x in view_lengths],
        "view_valid": [bool(np.asarray(jax.device_get(prefix.mask[:, s:e])).any()) for s, e in prefix.spans.image_spans.values()],
        "image_sha1": [image_sha1(np.asarray(obs_record["images"][0])), image_sha1(np.asarray(obs_record["images"][1])), None],
        "task_id": int(SUITE_ID[action_record["suite"]]),
        "action_seed": int(dataset_index % (2**31 - 1)),
        "checkpoint_path": args.checkpoint,
        **score_meta,
    }


def feature_record(meta: dict, prefix, sample, expert_norm: np.ndarray) -> dict:
    visual_idx = np.asarray(prefix.spans.visual_indices, dtype=np.int64)
    visual_valid = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
    view_lengths = [end - start for start, end in prefix.spans.image_spans.values()]
    pos, cam = view_metadata(view_lengths)
    tokens = np.asarray(jax.device_get(prefix.tokens[0]), dtype=np.float16)
    feat = tokens[visual_idx, :]
    if prefix.spans.language_span is not None:
        s, e = prefix.spans.language_span
        instr = tokens[s:e, :].mean(axis=0).astype(np.float16)
    else:
        instr = np.zeros(tokens.shape[-1], dtype=np.float16)
    return {
        "meta": meta,
        "token_feat": torch.from_numpy(feat.astype(np.float16, copy=False)),
        "instr_embed": torch.from_numpy(instr.astype(np.float16, copy=False)),
        "pos": torch.from_numpy(pos.astype(np.float32)),
        "cam_id": torch.from_numpy(cam.astype(np.int64)),
        "valid_token_mask": torch.from_numpy(visual_valid.astype(np.bool_)),
        "state": torch.from_numpy(np.asarray(sample["state"], dtype=np.float32)),
        "actions": torch.from_numpy(np.asarray(expert_norm, dtype=np.float32)),
    }


def make_labels(meta: dict, v1: np.ndarray, v2: np.ndarray, self_objective: float, residual_objective: float, expert_raw, expert_norm, expert_valid):
    valid = np.asarray(meta["visual_valid_mask"], dtype=bool)
    v3 = np.full_like(v1, -np.inf, dtype=np.float32)
    r1 = rank_norm(v1, valid)
    r2 = rank_norm(v2, valid)
    v3[valid] = 0.5 * r1[valid] + 0.5 * r2[valid]
    v3[~valid] = -np.inf
    v1_row = record(meta, v1, valid, version="v1_self_action", objective="fm_self_action_energy", objective_value=self_objective, expert_raw=expert_raw, expert_norm=expert_norm, expert_valid=expert_valid)
    v2_row = record(meta, v2, valid, version="v2_expert_residual", objective="fm_expert_residual_l2_mean", objective_value=residual_objective, expert_raw=expert_raw, expert_norm=expert_norm, expert_valid=expert_valid)
    norms = normalize_scores(v3, valid)
    v3_row = {
        **meta,
        "schema_version": "pi05_true_fm_gradient_v3mix_stageaware_vjp_v1",
        "label_version": "v3mix_ranknorm",
        "label_type": "pi05_rank_normalized_blend_self_action_and_expert_residual",
        "objective": "v3mix_0p5_ranknorm_v1_plus_0p5_ranknorm_v2",
        "objective_value": float(self_objective),
        "residual_objective_value": float(residual_objective),
        "residual_error": float(residual_objective),
        "causal_scores_raw": norms["raw"],
        "causal_scores": norms["raw"],
        "causal_scores_sum_norm": norms["sum_norm"],
        "causal_scores_max_norm": norms["max_norm"],
        "causal_scores_log1p_sum_norm": norms["log1p_sum_norm"],
        "causal_scores_self_raw": np.where(valid, v1, 0.0).astype(np.float32),
        "causal_scores_residual_raw": np.where(valid, v2, 0.0).astype(np.float32),
        "num_vis_tokens": int(v3.size),
        "num_visual_tokens": int(v3.size),
        "gradient_target": "v3mix_ranknorm",
        "hidden_alignment": "openpi_pi05_visual_prefix_embeddings_before_gemma_llm",
        "expert_action_raw": expert_raw,
        "expert_action_norm": expert_norm,
        "expert_action_valid_mask": expert_valid,
        "created_at_unix": time.time(),
    }
    return {"v1": v1_row, "v2": v2_row, "v3mix": v3_row}


def process_shard(args, policy, scorer: TrueGradientKernelVJP, row: dict) -> dict:
    sid = int(row["shard_id"])
    started = time.time()
    with open(row["obs_path"], "rb") as f:
        obs_records = pickle.load(f)
    with open(row["action_path"], "rb") as f:
        action_records = pickle.load(f)
    if len(obs_records) != len(action_records):
        raise RuntimeError(f"shard {sid}: obs/action count mismatch")
    model = policy._model
    labels = []
    cache_records = []
    stats = {
        "shard_id": sid,
        "suite": row["suite"],
        "num_input_frames": len(obs_records),
        "num_output_frames": 0,
        "v1_shape": None,
        "v2_shape": None,
        "v3_shape": None,
        "valid_visual_tokens": [],
        "prefix_len": [],
        "gradient_s": 0.0,
        "feature_s": 0.0,
        "io_s": 0.0,
    }
    for i, (obs_record, action_record) in enumerate(zip(obs_records, action_records)):
        t0 = time.perf_counter()
        observation, sample, _ = obs_from_record(policy, obs_record)
        expert_norm = np.asarray(action_record["expert_action_norm"], dtype=np.float32)
        expert_raw = np.asarray(action_record["expert_action_raw"], dtype=np.float32)
        expert_valid = np.asarray(action_record["expert_action_valid_mask"], dtype=np.float32)
        rng = jax.random.PRNGKey(int(action_record["action_seed"]))
        noise = jax.random.normal(rng, (1, model.action_horizon, model.action_dim))
        v1, v2, obj1, obj2, score_meta, prefix = scorer.scores(observation, noise, expert_norm, return_prefix=True)
        stats["gradient_s"] += time.perf_counter() - t0

        t1 = time.perf_counter()
        meta = make_common_meta(args, obs_record, action_record, prefix, sample, score_meta)
        label_rows = make_labels(meta, v1, v2, obj1, obj2, expert_raw, expert_norm, expert_valid)
        labels.append(label_rows)
        cache_records.append(feature_record(meta, prefix, sample, expert_norm))
        stats["feature_s"] += time.perf_counter() - t1
        stats["num_output_frames"] += 1
        stats["v1_shape"] = list(v1.shape)
        stats["v2_shape"] = list(v2.shape)
        stats["v3_shape"] = list(label_rows["v3mix"]["causal_scores_raw"].shape)
        stats["valid_visual_tokens"].append(int(meta["num_valid_visual_tokens"]))
        stats["prefix_len"].append(int(meta["prefix_len"]))
        if (i + 1) % 50 == 0:
            print(f"[WORKER {args.worker_id}] shard {sid} {i+1}/{len(obs_records)}", flush=True)

    out = Path(args.output_dir)
    labels_path = out / "labels_shards" / f"labels_shard_{sid:05d}.pkl"
    cache_path = out / "feature_cache_shards" / f"shard_{sid:05d}.pt"
    t2 = time.perf_counter()
    atomic_pickle(labels_path, labels)
    tmp_cache = cache_path.with_suffix(cache_path.suffix + ".tmp")
    torch.save({"schema_version": "pi05_stageaware_feature_cache_v1", "records": cache_records}, tmp_cache)
    tmp_cache.replace(cache_path)
    stats["io_s"] += time.perf_counter() - t2
    stats["elapsed_s"] = time.time() - started
    stats["avg_time_per_frame"] = stats["elapsed_s"] / max(stats["num_output_frames"], 1)
    stats["labels_path"] = str(labels_path)
    stats["feature_cache_path"] = str(cache_path)
    stats["valid_visual_tokens_minmax"] = [int(min(stats["valid_visual_tokens"])), int(max(stats["valid_visual_tokens"]))]
    stats["prefix_len_minmax"] = [int(min(stats["prefix_len"])), int(max(stats["prefix_len"]))]
    stats.pop("valid_visual_tokens", None)
    stats.pop("prefix_len", None)
    atomic_json(out / "summaries" / f"summary_shard_{sid:05d}.json", stats)
    atomic_json(out / "done" / f"done_shard_{sid:05d}.json", {"ok": True, "worker_id": args.worker_id, **stats})
    return stats


def load_policy(args):
    cfg = openpi_config.get_config("pi05_libero")
    return policy_config.create_trained_policy(cfg, args.checkpoint)


def worker(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    ensure_dirs(out)
    work = load_work(out)
    policy = load_policy(args)
    scorer = TrueGradientKernelVJP(policy._model)
    total = 0
    started = time.time()
    while True:
        row = claim_next(out, work, args.worker_id)
        if row is None:
            break
        sid = int(row["shard_id"])
        try:
            stats = process_shard(args, policy, scorer, row)
            total += int(stats["num_output_frames"])
            elapsed = time.time() - started
            remaining = sum(r["num_frames"] for r in work if not (out / "done" / f"done_shard_{int(r['shard_id']):05d}.json").exists())
            print(f"[WORKER {args.worker_id}] done shard {sid}: {stats['num_output_frames']} frames, "
                  f"{stats['avg_time_per_frame']:.2f}s/frame, total={total}, remaining~{remaining}", flush=True)
        except Exception as exc:
            atomic_json(out / "errors" / f"error_shard_{sid:05d}.json", {
                "ok": False,
                "worker_id": args.worker_id,
                "shard": row,
                "error": repr(exc),
                "time": time.time(),
            })
            print(f"[WORKER {args.worker_id}] ERROR shard {sid}: {exc!r}", flush=True)
    print(f"[WORKER_DONE] worker={args.worker_id} total_frames={total} elapsed_s={time.time()-started:.1f}", flush=True)


def compare_topk(a: np.ndarray, b: np.ndarray, valid: np.ndarray, keep: float) -> float:
    idx = np.where(valid)[0]
    k = max(1, int(round(idx.size * keep)))
    aa = idx[np.argsort(a[idx])[-k:]]
    bb = idx[np.argsort(b[idx])[-k:]]
    return len(set(map(int, aa)) & set(map(int, bb))) / float(k)


def sanity(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    ensure_dirs(out)
    work = load_work(out)
    policy = load_policy(args)
    vjp = TrueGradientKernelVJP(policy._model)
    jac = TrueGradientKernel(policy._model)
    keeps = [float(x) for x in args.sanity_topk.split(",") if x]
    rows = []
    n_target = int(args.max_frames or 50)
    started = time.time()
    for shard in work:
        with open(shard["obs_path"], "rb") as f:
            obs_records = pickle.load(f)
        with open(shard["action_path"], "rb") as f:
            action_records = pickle.load(f)
        for obs_record, action_record in zip(obs_records, action_records):
            if len(rows) >= n_target:
                break
            observation, _, _ = obs_from_record(policy, obs_record)
            expert_norm = np.asarray(action_record["expert_action_norm"], dtype=np.float32)
            rng = jax.random.PRNGKey(int(action_record["action_seed"]))
            noise = jax.random.normal(rng, (1, policy._model.action_horizon, policy._model.action_dim))
            t0 = time.perf_counter()
            v1j, v2j, _, _ = jac.scores(observation, noise, expert_norm)
            tj = time.perf_counter() - t0
            t1 = time.perf_counter()
            v1v, v2v, _, _, _ = vjp.scores(observation, noise, expert_norm)
            tv = time.perf_counter() - t1
            valid = np.isfinite(v1j)
            r1j, r2j = rank_norm(v1j, valid), rank_norm(v2j, valid)
            r1v, r2v = rank_norm(v1v, valid), rank_norm(v2v, valid)
            v3j = np.where(valid, 0.5 * r1j + 0.5 * r2j, -np.inf)
            v3v = np.where(valid, 0.5 * r1v + 0.5 * r2v, -np.inf)
            row = {
                "suite": shard["suite"],
                "dataset_index": int(action_record["dataset_index"]),
                "t_jacrev_s": tj,
                "t_vjp_s": tv,
            }
            for name, a, b in (("v1", v1j, v1v), ("v2", v2j, v2v), ("v3mix", v3j, v3v)):
                av, bv = a[valid], b[valid]
                row[f"{name}_spearman"] = float(np.corrcoef(np.argsort(np.argsort(av)), np.argsort(np.argsort(bv)))[0, 1])
                for keep in keeps:
                    row[f"{name}_topk_{keep:.1f}"] = compare_topk(a, b, valid, keep)
            rows.append(row)
            print(f"[SANITY] {len(rows)}/{n_target} jac={tj:.2f}s vjp={tv:.2f}s", flush=True)
        if len(rows) >= n_target:
            break
    summary = {
        "schema_version": "pi05_stageaware_vjp_jacrev_sanity_v1",
        "num_frames": len(rows),
        "elapsed_s": time.time() - started,
        "avg_jacrev_s": float(np.mean([r["t_jacrev_s"] for r in rows])),
        "avg_vjp_s": float(np.mean([r["t_vjp_s"] for r in rows])),
        "means": {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k.endswith("spearman") or "_topk_" in k} if rows else {},
        "pass": bool(rows) and all(float(np.mean([r[k] for r in rows])) >= 0.995 for k in rows[0] if k.endswith("spearman")),
    }
    (out / "sanity_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    atomic_json(out / "sanity_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["pass"]:
        raise SystemExit("VJP sanity failed")


def benchmark(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    ensure_dirs(out)
    work = load_work(out)
    policy = load_policy(args)
    scorer = TrueGradientKernelVJP(policy._model)
    n = int(args.max_frames or 32)
    # Use a temporary synthetic shard copied from the first work item, truncated
    # in memory only.  No production done marker is written.
    row = dict(work[0])
    with open(row["obs_path"], "rb") as f:
        obs_records = pickle.load(f)[:n]
    with open(row["action_path"], "rb") as f:
        action_records = pickle.load(f)[:n]
    tmp = out / "benchmark_tmp"
    tmp.mkdir(exist_ok=True)
    obs_tmp = tmp / "obs.pkl"
    act_tmp = tmp / "act.pkl"
    atomic_pickle(obs_tmp, obs_records)
    atomic_pickle(act_tmp, action_records)
    row.update({"shard_id": 99999, "obs_path": str(obs_tmp), "action_path": str(act_tmp), "num_frames": len(obs_records)})
    stats = process_shard(args, policy, scorer, row)
    atomic_json(out / "benchmark_summary.json", stats)
    # Remove benchmark payload outputs so finalize cannot pick them up.
    for p in (out / "labels_shards" / "labels_shard_99999.pkl", out / "feature_cache_shards" / "shard_99999.pt", out / "done" / "done_shard_99999.json", out / "summaries" / "summary_shard_99999.json"):
        if p.exists():
            p.unlink()
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(stats, indent=2), flush=True)


def finalize(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    work = load_work(out)
    done = sorted((out / "done").glob("done_shard_*.json"))
    errors = sorted((out / "errors").glob("error_shard_*.json"))
    if errors:
        raise RuntimeError(f"Refusing to finalize with {len(errors)} error shards: {[p.name for p in errors[:8]]}")
    if len(done) != len(work):
        raise RuntimeError(f"Only {len(done)}/{len(work)} shards done; not finalizing")

    labels_by_version = {"v1": [], "v2": [], "v3mix": []}
    by_suite = {v: {s: [] for s in SUITES} for v in labels_by_version}
    label_files = sorted((out / "labels_shards").glob("labels_shard_*.pkl"))
    for path in label_files:
        rows = pickle.load(path.open("rb"))
        for item in rows:
            for version in labels_by_version:
                row = item[version]
                labels_by_version[version].append(row)
                by_suite[version][row["suite"]].append(row)

    for version, rows in labels_by_version.items():
        label_dir = out / f"labels_{version}"
        label_dir.mkdir(parents=True, exist_ok=True)
        atomic_pickle(label_dir / "gradient_labels_all.pkl", rows)
        for suite in SUITES:
            atomic_pickle(label_dir / f"gradient_labels_{suite}.pkl", by_suite[version][suite])
            atomic_json(label_dir / f"gradient_labels_{suite}_summary.json", {
                "schema_version": "pi05_stageaware_vjp_label_summary_v1",
                "suite": suite,
                "label_version": version,
                "num_records": len(by_suite[version][suite]),
                "timestep": 0.3,
                "gradient_method": "vjp",
            })
        atomic_json(label_dir / "summary.json", {
            "schema_version": "pi05_stageaware_vjp_label_summary_v1",
            "label_version": version,
            "num_records": len(rows),
            "suite_counts": {suite: len(by_suite[version][suite]) for suite in SUITES},
            "timestep": 0.3,
            "gradient_method": "vjp",
        })

    cache_dir = out / "feature_cache"
    (cache_dir / "shards").mkdir(parents=True, exist_ok=True)
    shard_infos = []
    for src in sorted((out / "feature_cache_shards").glob("shard_*.pt")):
        dst = cache_dir / "shards" / src.name
        if not dst.exists():
            os.link(src, dst)
        try:
            data = torch.load(src, map_location="cpu", weights_only=False)
            num_records = len(data["records"])
        except Exception:
            num_records = 0
        shard_infos.append({"file": src.name, "num_records": int(num_records)})
    atomic_json(cache_dir / "index.json", {
        "schema_version": "pi05_stageaware_vjp_feature_cache_v1",
        "num_records": int(sum(x["num_records"] for x in shard_infos)),
        "num_shards": len(shard_infos),
        "shards": shard_infos,
        "label_dirs": {version: str(out / f"labels_{version}") for version in labels_by_version},
        "created_at_unix": time.time(),
    })
    summary(args)
    print("[FINALIZE_DONE]", out, flush=True)


def summary(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    work = load_work(out)
    done_files = sorted((out / "done").glob("done_shard_*.json"))
    error_files = sorted((out / "errors").glob("error_shard_*.json"))
    done_rows = [json.loads(p.read_text()) for p in done_files]
    result = {
        "schema_version": "pi05_stageaware_vjp_generation_summary_v1",
        "output_dir": str(out),
        "total_shards": len(work),
        "done_shards": len(done_files),
        "error_shards": len(error_files),
        "total_frames": int(sum(r["num_frames"] for r in work)),
        "done_frames": int(sum(r.get("num_output_frames", 0) for r in done_rows)),
        "suite_frames": {suite: int(sum(r["num_frames"] for r in work if r["suite"] == suite)) for suite in SUITES},
        "done_suite_frames": {suite: int(sum(r.get("num_output_frames", 0) for r in done_rows if r.get("suite") == suite)) for suite in SUITES},
        "avg_time_per_frame_done": float(np.mean([r["avg_time_per_frame"] for r in done_rows])) if done_rows else None,
        "avg_gradient_s_per_shard": float(np.mean([r["gradient_s"] for r in done_rows])) if done_rows else None,
        "errors": [p.name for p in error_files],
        "pass": len(done_files) == len(work) and not error_files,
    }
    atomic_json(out / "global_summary.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if result["pass"]:
        print("PASS: PI0.5 VJP shard-balanced label generation completed successfully", flush=True)


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    ensure_dirs(out)
    if args.mode == "prepare":
        prepare_work(args)
    elif args.mode == "worker":
        worker(args)
    elif args.mode == "sanity":
        sanity(args)
    elif args.mode == "benchmark":
        benchmark(args)
    elif args.mode == "finalize":
        finalize(args)
    elif args.mode == "summary":
        summary(args)


if __name__ == "__main__":
    main()
