#!/usr/bin/env python3
"""Task-aligned CogACT labels/cache from Fractal Google Robot data.

Targets the SIMPLER Google Robot VM/VA task families:
Pick Coke Can, Move Near, Drawer open/close, and Open Top Drawer + Place Apple.
Each selected successful trajectory contributes 20 uniform frames plus 5
action-change key frames.  Labels use full DDIM final-action gradients.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
COGACT_ROOT = Path(os.environ.get("COGACT_ROOT", str(ROOT / "openvla-oft" / "CogACT")))
for path in (ROOT, COGACT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from vla import load_vla  # noqa: E402
from code_for_analysis.cogact_pruning.cogact_full_action_utils import (  # noqa: E402
    TASK_QUOTAS,
    ProjectorHook,
    choose_task_group,
    expert_chunk,
    full_action_scores,
    image_sha1,
    make_label_rows,
    maybe_va_augment,
    normalize_actions,
    normalize_instruction,
    stable_int_hash,
    step_action,
    task_candidates,
    token_positions_16x16,
)
from code_for_analysis.cogact_pruning.generate_cogact_fractal_uniform_labels import (  # noqa: E402
    sample_stageaware_google_robot,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["prepare_manifest", "worker", "finalize", "summary"], required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--ckpt", default="checkpoints/CogACT-Base/checkpoints/CogACT-Base.pt")
    p.add_argument("--tfds_builder_dir", default="data/fractal20220817_data")
    p.add_argument("--tfds_name", default="fractal20220817_data:0.1.0")
    p.add_argument("--tfds_data_dir", default="gs://gresearch/robotics")
    p.add_argument("--read_local_tfrecords", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    p.add_argument("--manifest_json", default="")
    p.add_argument("--max_episodes_scan", type=int, default=0)
    p.add_argument("--max_labels", type=int, default=0)
    p.add_argument("--flush_every", type=int, default=64)
    p.add_argument("--uniform_frames", type=int, default=20)
    p.add_argument("--event_frames", type=int, default=5)
    p.add_argument("--ddim_steps", type=int, default=10)
    p.add_argument("--cfg_scale", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=20260711)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--va_aug_fraction", type=float, default=0.25)
    p.add_argument("--require_success", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--success_source", choices=["aspects", "reward", "aspects_or_reward"], default="aspects_or_reward")
    p.add_argument("--allow_incomplete_quotas", action="store_true")
    return p.parse_args()


def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_pickle(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def ensure_dirs(out: Path) -> None:
    for name in ("labels_shards", "feature_cache_shards", "labels_v1", "labels_v2", "labels_v3mix", "feature_cache", "summaries", "workers"):
        (out / name).mkdir(parents=True, exist_ok=True)


def open_dataset(args: argparse.Namespace):
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass
    if args.read_local_tfrecords and args.tfds_builder_dir:
        builder_dir = Path(args.tfds_builder_dir)
        files = sorted(builder_dir.glob("fractal20220817_data-train.tfrecord-*-of-01024"))
        if files:
            builder = tfds.builder_from_directory(str(builder_dir))

            def _iter():
                ds = tf.data.TFRecordDataset([str(p) for p in files], num_parallel_reads=1)
                for raw in ds:
                    yield builder.info.features.deserialize_example(raw.numpy())

            return _iter()
    if args.tfds_builder_dir:
        return tfds.builder_from_directory(args.tfds_builder_dir).as_dataset(split="train", shuffle_files=False)
    return tfds.load(args.tfds_name, data_dir=args.tfds_data_dir, split="train", shuffle_files=False)


def _scalar(x, default=None):
    try:
        if hasattr(x, "numpy"):
            x = x.numpy()
        arr = np.asarray(x)
        if arr.shape == ():
            return arr.item()
        if arr.size == 1:
            return arr.reshape(-1)[0].item()
    except Exception:
        pass
    return default


def episode_success_details(episode: dict[str, Any], steps: list[dict[str, Any]] | None = None, source: str = "aspects_or_reward") -> dict[str, Any]:
    aspects = episode.get("aspects", {})
    val = aspects.get("success", True)
    aspects_raw = _scalar(val, False)
    aspects_success = bool(aspects_raw)
    reward_success = False
    reward_sum = 0.0
    max_reward = 0.0
    any_terminal = False
    if steps is not None:
        rewards = []
        terminals = []
        for step in steps:
            rewards.append(float(_scalar(step.get("reward", 0.0), 0.0) or 0.0))
            terminals.append(bool(_scalar(step.get("is_terminal", False), False)))
        reward_sum = float(np.sum(rewards)) if rewards else 0.0
        max_reward = float(np.max(rewards)) if rewards else 0.0
        reward_success = bool(max_reward > 0.0 or reward_sum > 0.0)
        any_terminal = bool(any(terminals))
    if source == "aspects":
        success = aspects_success
        used = "aspects" if success else "none"
    elif source == "reward":
        success = reward_success
        used = "reward" if success else "none"
    else:
        success = aspects_success or reward_success
        if aspects_success:
            used = "aspects"
        elif reward_success:
            used = "reward"
        else:
            used = "none"
    return {
        "success": bool(success),
        "success_source_used": used,
        "aspects_success": bool(aspects_success),
        "aspects_success_raw": bool(aspects_raw),
        "reward_success": bool(reward_success),
        "reward_sum": float(reward_sum),
        "max_reward": float(max_reward),
        "any_terminal": bool(any_terminal),
    }


def episode_success(episode: dict[str, Any], steps: list[dict[str, Any]] | None = None, source: str = "aspects_or_reward") -> bool:
    return bool(episode_success_details(episode, steps, source).get("success", False))


def frame_records(steps: list[dict[str, Any]], uniform_frames: int, event_frames: int):
    return sample_stageaware_google_robot(steps, uniform_frames=uniform_frames, event_frames=event_frames)


def frame_records_from_manifest(row: dict[str, Any]) -> list[Any] | None:
    frames = row.get("sampled_frames")
    if not frames:
        return None
    out = []
    for item in frames:
        out.append(
            SimpleNamespace(
                index=int(item["index"]),
                reason=str(item.get("reason", "manifest")),
                rank=int(item.get("rank", len(out))),
                target_count=int(item.get("target_count", len(frames))),
                actual_count=int(item.get("actual_count", len(frames))),
                short_trajectory=bool(item.get("short_trajectory", False)),
            )
        )
    return out


def step_instruction(steps: list[dict[str, Any]]) -> str:
    raw = steps[0]["observation"]["natural_language_instruction"]
    if isinstance(raw, bytes):
        return raw.decode("utf-8")
    if hasattr(raw, "decode"):
        return raw.decode("utf-8")
    return str(raw)


def manifest_path(args: argparse.Namespace) -> Path:
    if args.manifest_json:
        return Path(args.manifest_json)
    return Path(args.output_dir) / "manifest_task10k.json"


def prepare_manifest(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    ensure_dirs(out)
    ds = open_dataset(args)
    counts = defaultdict(int)
    rows: list[dict[str, Any]] = []
    scanned = 0
    started = time.time()
    for ep_idx, episode in enumerate(ds):
        if args.max_episodes_scan and scanned >= args.max_episodes_scan:
            break
        scanned += 1
        steps = list(episode["steps"].as_numpy_iterator())
        if not steps:
            continue
        success_info = episode_success_details(episode, steps, args.success_source)
        if args.require_success and not success_info["success"]:
            continue
        instruction = step_instruction(steps)
        group = choose_task_group(task_candidates(instruction), counts)
        if group is None:
            continue
        sampled = frame_records(steps, args.uniform_frames, args.event_frames)
        if not sampled:
            continue
        reason_counts = Counter(str(x.reason) for x in sampled)
        counts[group] += 1
        rows.append(
            {
                "manifest_index": len(rows),
                "episode_index": int(ep_idx),
                "task_group": group,
                "instruction": instruction,
                "num_steps": len(steps),
                "num_sampled_frames": len(sampled),
                "sampling_strategy": "uniform20_plus_5_action_keyframes",
                "sampling_reason_counts": dict(reason_counts),
                "sampled_frames": [
                    {
                        "index": int(frame.index),
                        "reason": str(frame.reason),
                        "rank": int(frame.rank),
                        "target_count": int(frame.target_count),
                        "actual_count": int(frame.actual_count),
                        "short_trajectory": bool(frame.short_trajectory),
                    }
                    for frame in sampled
                ],
                **success_info,
            }
        )
        print(f"[manifest] n={len(rows)} group={group} counts={dict(counts)}", flush=True)
        if all(counts[g] >= TASK_QUOTAS[g] for g in TASK_QUOTAS):
            break
    complete = all(counts[g] >= TASK_QUOTAS[g] for g in TASK_QUOTAS)
    obj = {
        "schema_version": "cogact_fractal_task10k_manifest_v1",
        "created_at_unix": time.time(),
        "elapsed_s": time.time() - started,
        "tfds_builder_dir": args.tfds_builder_dir,
        "tfds_name": args.tfds_name,
        "require_success": bool(args.require_success),
        "success_source": args.success_source,
        "uniform_frames": int(args.uniform_frames),
        "event_frames": int(args.event_frames),
        "scanned_episodes": int(scanned),
        "num_episodes": len(rows),
        "task_counts": dict(counts),
        "quotas": TASK_QUOTAS,
        "complete": bool(complete),
        "rows": rows,
    }
    path = manifest_path(args)
    atomic_json(path, obj)
    if not complete and not args.allow_incomplete_quotas:
        missing = {g: TASK_QUOTAS[g] - counts.get(g, 0) for g in TASK_QUOTAS if counts.get(g, 0) < TASK_QUOTAS[g]}
        raise RuntimeError(f"manifest quotas incomplete from available data: {missing}; saved partial manifest to {path}")
    print("[manifest_done] " + json.dumps({k: obj[k] for k in ("num_episodes", "task_counts", "complete")}, ensure_ascii=False), flush=True)


def make_meta(
    args: argparse.Namespace,
    *,
    group: str,
    ep_idx: int,
    frame,
    frame_idx: int,
    instruction: str,
    image: Image.Image,
    score,
    expert_raw,
    expert_norm,
    expert_valid,
    augmented: bool,
    success_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n_vis = int(score.v1.shape[0])
    valid = np.ones(n_vis, dtype=np.bool_)
    dataset_index = stable_int_hash(f"cogact:{group}:{ep_idx}:{frame_idx}:{augmented}:{args.seed}")
    success_info = success_info or {}
    return {
        "dataset_index": int(dataset_index),
        "dataset": "fractal20220817_data",
        "suite": "simpler_google_robot",
        "task_group": group,
        "episode_index": int(ep_idx),
        "episode_id": int(ep_idx),
        "frame_index": int(frame_idx),
        "instruction": instruction,
        "language_instruction": instruction,
        "sampling_strategy": "uniform20_plus_5_action_keyframes",
        "sampling_reason": frame.reason,
        "sampling_rank": int(frame.rank),
        "sampling_target_count": int(frame.target_count),
        "sampling_actual_count": int(frame.actual_count),
        "short_trajectory": bool(frame.short_trajectory),
        "success_source": args.success_source,
        "success_source_used": success_info.get("success_source_used", ""),
        "aspects_success": bool(success_info.get("aspects_success", False)),
        "reward_success": bool(success_info.get("reward_success", False)),
        "reward_sum": float(success_info.get("reward_sum", 0.0)),
        "max_reward": float(success_info.get("max_reward", 0.0)),
        "any_terminal": bool(success_info.get("any_terminal", False)),
        "augmented": bool(augmented),
        "augmentation": "va_light" if augmented else "none",
        "image_sha1": image_sha1(image),
        "num_visual_tokens": n_vis,
        "num_vis_tokens": n_vis,
        "num_valid_visual_tokens": n_vis,
        "visual_valid_mask": valid,
        "view_lengths": [n_vis],
        "view_valid": [True],
        "num_denoising_steps": int(args.ddim_steps),
        "cfg_scale": float(args.cfg_scale),
        "gradient_implementation": "cogact_final_action_full_ddim_reverse_autograd",
        "self_gradient_sum": float(score.grad_self_sum),
        "residual_gradient_sum": float(score.grad_residual_sum),
        "checkpoint_path": args.ckpt,
        "expert_action_raw": expert_raw,
        "expert_action_norm": expert_norm,
        "expert_action_valid_mask": expert_valid,
    }


def feature_record(meta: dict[str, Any], score) -> dict[str, Any]:
    n = int(score.visual_features.shape[1] if score.visual_features.ndim == 3 else score.visual_features.shape[0])
    feat = score.visual_features[0] if score.visual_features.ndim == 3 else score.visual_features
    return {
        "meta": meta,
        "token_feat": torch.from_numpy(np.asarray(feat, dtype=np.float16)),
        "instr_embed": torch.from_numpy(np.asarray(score.instr_embed, dtype=np.float16)),
        "pos": torch.from_numpy(token_positions_16x16(n).astype(np.float32)),
        "cam_id": torch.zeros(n, dtype=torch.long),
        "valid_token_mask": torch.ones(n, dtype=torch.bool),
    }


def flush(out: Path, worker_id: int, shard_id: int, labels: list[dict], cache: list[dict]) -> dict[str, Any]:
    global_id = int(worker_id) * 100_000 + int(shard_id)
    label_path = out / "labels_shards" / f"labels_shard_{global_id:05d}.pkl"
    cache_path = out / "feature_cache_shards" / f"shard_{global_id:05d}.pt"
    atomic_pickle(label_path, labels)
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    torch.save({"schema_version": "cogact_singleview_feature_cache_v1", "records": cache}, tmp)
    tmp.replace(cache_path)
    return {"shard_id": global_id, "num_records": len(labels), "labels_path": str(label_path), "feature_cache_path": str(cache_path)}


def worker(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    ensure_dirs(out)
    print(json.dumps(vars(args), indent=2), flush=True)
    ds = open_dataset(args)
    manifest_rows: list[dict[str, Any]] = []
    manifest_by_ep: dict[int, dict[str, Any]] = {}
    if args.manifest_json:
        manifest_obj = json.loads(Path(args.manifest_json).read_text(encoding="utf-8"))
        all_rows = manifest_obj.get("rows", manifest_obj if isinstance(manifest_obj, list) else [])
        manifest_rows = [row for i, row in enumerate(all_rows) if (i % args.num_workers) == args.worker_id]
        manifest_by_ep = {int(row["episode_index"]): row for row in manifest_rows}
        print(f"[worker_manifest] worker={args.worker_id}/{args.num_workers} episodes={len(manifest_rows)} source={args.manifest_json}", flush=True)
    vla = load_vla(args.ckpt, load_for_training=False, action_model_type="DiT-B", future_action_window_size=15, action_dim=7)
    vla.vlm = vla.vlm.to(torch.bfloat16)
    vla = vla.to(args.device).eval()
    stats = vla.get_action_stats("fractal20220817_data")
    stats = stats["action"] if isinstance(stats, dict) and "action" in stats else stats
    hook = ProjectorHook(vla.vlm.projector)
    counts = defaultdict(int)
    labels: list[dict] = []
    cache: list[dict] = []
    shard_infos: list[dict] = []
    episode_rows: list[dict] = []
    written = 0
    scanned = 0
    used_episodes = 0
    processed_manifest: set[int] = set()
    started = time.time()
    try:
        for ep_idx, episode in enumerate(ds):
            if args.max_episodes_scan and scanned >= args.max_episodes_scan:
                break
            if manifest_by_ep:
                if ep_idx not in manifest_by_ep:
                    continue
                manifest_row = manifest_by_ep[ep_idx]
            else:
                manifest_row = {}
            if not manifest_by_ep and args.num_workers > 1 and (ep_idx % args.num_workers) != args.worker_id:
                continue
            scanned += 1
            steps = list(episode["steps"].as_numpy_iterator())
            if not steps:
                continue
            success_info = episode_success_details(episode, steps, args.success_source)
            if args.require_success and not success_info["success"]:
                continue
            instruction = step_instruction(steps)
            if manifest_row:
                group = str(manifest_row["task_group"])
            else:
                group = choose_task_group(task_candidates(instruction), counts)
                if group is None:
                    continue
            sampled = frame_records_from_manifest(manifest_row) if manifest_row else None
            if sampled is None:
                sampled = frame_records(steps, args.uniform_frames, args.event_frames)
            if not sampled:
                continue
            counts[group] += 1
            used_episodes += 1
            episode_rows.append({
                "episode_index": int(ep_idx),
                "task_group": group,
                "instruction": instruction,
                "num_frames": len(sampled),
                "sampling_reason_counts": dict(Counter(str(x.reason) for x in sampled)),
                **success_info,
            })
            if manifest_row:
                processed_manifest.add(int(ep_idx))
            for frame in sampled:
                frame_idx = int(frame.index)
                pil = Image.fromarray(steps[frame_idx]["observation"]["image"])
                augmented = bool(args.va_aug_fraction > 0 and (stable_int_hash(f"{ep_idx}:{frame_idx}") % 10000) < int(args.va_aug_fraction * 10000))
                if augmented:
                    pil = maybe_va_augment(pil, args.seed + ep_idx * 1009 + frame_idx)
                expert_raw, expert_valid = expert_chunk(steps, frame_idx, horizon=vla.future_action_window_size + 1)
                expert_norm = normalize_actions(expert_raw, stats)
                seed = args.seed + stable_int_hash(f"{group}:{ep_idx}:{frame_idx}:{augmented}")
                t0 = time.perf_counter()
                score = full_action_scores(vla, hook, pil, instruction, expert_norm, expert_valid, ddim_steps=args.ddim_steps, cfg_scale=args.cfg_scale, seed=seed)
                grad_s = time.perf_counter() - t0
                if score.v1.shape[0] != 256:
                    raise RuntimeError(f"expected 256 visual tokens, got {score.v1.shape}")
                meta = make_meta(args, group=group, ep_idx=ep_idx, frame=frame, frame_idx=frame_idx, instruction=instruction, image=pil, score=score, expert_raw=expert_raw, expert_norm=expert_norm, expert_valid=expert_valid, augmented=augmented, success_info=success_info)
                labels.append(make_label_rows(meta, score, expert_raw, expert_norm, expert_valid))
                cache.append(feature_record(meta, score))
                written += 1
                if written % 10 == 0:
                    print(f"[label] worker={args.worker_id} n={written} group={group} grad={grad_s:.2f}s elapsed_h={(time.time()-started)/3600:.2f}", flush=True)
                if len(labels) >= args.flush_every:
                    shard_infos.append(flush(out, args.worker_id, len(shard_infos), labels, cache))
                    labels, cache = [], []
                if args.max_labels and written >= args.max_labels:
                    break
            if args.max_labels and written >= args.max_labels:
                break
            if manifest_by_ep and len(processed_manifest) >= len(manifest_by_ep):
                break
            if all(counts[g] >= TASK_QUOTAS[g] for g in TASK_QUOTAS):
                break
    finally:
        hook.close()
    if labels:
        shard_infos.append(flush(out, args.worker_id, len(shard_infos), labels, cache))
    summary = {
        "schema_version": "cogact_fractal_task10k_worker_summary_v1",
        "worker_id": int(args.worker_id),
        "num_labels": int(written),
        "used_episodes": int(used_episodes),
        "scanned_worker_episodes": int(scanned),
        "task_counts": dict(counts),
        "quotas": TASK_QUOTAS,
        "success_source": args.success_source,
        "manifest_json": args.manifest_json,
        "manifest_assigned_episodes": len(manifest_rows),
        "manifest_processed_episodes": len(processed_manifest),
        "elapsed_s": time.time() - started,
        "shards": shard_infos,
    }
    atomic_json(out / "workers" / f"worker_{args.worker_id:02d}_summary.json", summary)
    with (out / "workers" / f"worker_{args.worker_id:02d}_episodes.jsonl").open("w", encoding="utf-8") as f:
        for row in episode_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("[worker_done] " + json.dumps(summary, ensure_ascii=False), flush=True)


def finalize(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    ensure_dirs(out)
    labels_by_version = {"v1": [], "v2": [], "v3mix": []}
    by_group = {v: defaultdict(list) for v in labels_by_version}
    for path in sorted((out / "labels_shards").glob("labels_shard_*.pkl")):
        rows = pickle.load(path.open("rb"))
        for item in rows:
            for version in labels_by_version:
                row = item[version]
                labels_by_version[version].append(row)
                by_group[version][row["task_group"]].append(row)
    for version, rows in labels_by_version.items():
        label_dir = out / f"labels_{version}"
        label_dir.mkdir(parents=True, exist_ok=True)
        rows = sorted(rows, key=lambda r: int(r["dataset_index"]))
        atomic_pickle(label_dir / "gradient_labels_all.pkl", rows)
        for group, group_rows in sorted(by_group[version].items()):
            atomic_pickle(label_dir / f"gradient_labels_{group}.pkl", sorted(group_rows, key=lambda r: int(r["dataset_index"])))
        atomic_json(label_dir / "summary.json", {"schema_version": "cogact_fractal_task10k_label_summary_v1", "label_version": version, "num_records": len(rows), "task_counts": {g: len(v) for g, v in sorted(by_group[version].items())}})
    cache_dir = out / "feature_cache"
    (cache_dir / "shards").mkdir(parents=True, exist_ok=True)
    shard_infos = []
    for src in sorted((out / "feature_cache_shards").glob("shard_*.pt")):
        dst = cache_dir / "shards" / src.name
        if not dst.exists():
            os.link(src, dst)
        data = torch.load(src, map_location="cpu", weights_only=False)
        shard_infos.append({"file": src.name, "num_records": len(data["records"])})
    atomic_json(cache_dir / "index.json", {"schema_version": "cogact_singleview_feature_cache_index_v1", "num_records": int(sum(x["num_records"] for x in shard_infos)), "num_shards": len(shard_infos), "shards": shard_infos, "label_dirs": {v: str(out / f"labels_{v}") for v in labels_by_version}, "num_visual_tokens": 256})
    summary(args)


def summary(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    worker_summaries = []
    for path in sorted((out / "workers").glob("worker_*_summary.json")):
        worker_summaries.append(json.loads(path.read_text()))
    task_counts = defaultdict(int)
    for row in worker_summaries:
        for k, v in row.get("task_counts", {}).items():
            task_counts[k] += int(v)
    success_sources = sorted({str(row.get("success_source", "")) for row in worker_summaries if row.get("success_source")})
    result = {"schema_version": "cogact_fractal_task10k_generation_summary_v1", "output_dir": str(out), "num_workers": len(worker_summaries), "num_labels": int(sum(r.get("num_labels", 0) for r in worker_summaries)), "used_episodes": int(sum(r.get("used_episodes", 0) for r in worker_summaries)), "task_counts": dict(task_counts), "quotas": TASK_QUOTAS, "success_sources": success_sources}
    atomic_json(out / "global_summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    if args.mode == "prepare_manifest":
        prepare_manifest(args)
    elif args.mode == "worker":
        worker(args)
    elif args.mode == "finalize":
        finalize(args)
    else:
        summary(args)


if __name__ == "__main__":
    main()
