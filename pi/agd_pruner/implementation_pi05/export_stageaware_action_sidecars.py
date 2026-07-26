#!/usr/bin/env python3
"""Export PI0.5 stage-aware action sidecars.

The existing stage-aware observation shards intentionally contain images/state
only.  V2 expert-residual labels need the normalized Flow-Matching action chunk,
so this script reads the already verified manifest_*.jsonl files and exports a
small action sidecar with exactly the same ordering/sharding as obs_shard_*.pkl.

This keeps the openpi production label pass RLDS-free while avoiding a second
copy of the 20GB image observation cache.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "openvla-oft"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from causal_pruning.common.rlds_utils import iter_rlds_episodes, tensor_to_numpy  # noqa: E402

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SUITE_ID = {"libero_spatial": 1, "libero_object": 2, "libero_goal": 3, "libero_10": 4}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=SUITES, required=True)
    p.add_argument("--manifest_dir", default=f"{ROOT}/outputs/pi05_pruning/cache_pi05_stageaware")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--norm_stats", default="assets/pi05_libero/physical-intelligence/libero/norm_stats.json")
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--action_dim", type=int, default=32)
    p.add_argument("--shard_size", type=int, default=500)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_action_stats(path: str) -> tuple[np.ndarray, np.ndarray]:
    stats = json.loads(Path(path).read_text(encoding="utf-8"))["norm_stats"]["actions"]
    return np.asarray(stats["mean"], dtype=np.float32), np.asarray(stats["std"], dtype=np.float32)


def action_chunk(steps, step_index: int, horizon: int, action_dim: int, mean: np.ndarray, std: np.ndarray):
    raw = []
    valid = []
    for offset in range(horizon):
        idx = min(step_index + offset, len(steps) - 1)
        raw.append(np.asarray(tensor_to_numpy(steps[idx]["action"]), dtype=np.float32).reshape(-1)[:7])
        valid.append(float(step_index + offset < len(steps)))
    raw = np.stack(raw, axis=0).astype(np.float32)
    norm7 = (raw - mean) / (std + 1e-6)
    norm = np.zeros((horizon, action_dim), dtype=np.float32)
    norm[:, : norm7.shape[-1]] = norm7.astype(np.float32)
    return raw, norm, np.asarray(valid, dtype=np.float32)


def atomic_pickle(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir) / "action_sidecars" / args.suite
    if out.exists() and any(out.glob("action_shard_*.pkl")) and not args.overwrite:
        raise FileExistsError(f"{out} already contains action shards; pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.manifest_dir) / f"manifest_{args.suite}.jsonl"
    frames = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_episode: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for i, row in enumerate(frames):
        by_episode[int(row["episode_id"])].append((i, row))

    mean, std = load_action_stats(args.norm_stats)
    dataset_name, dataset_path, dataset = iter_rlds_episodes(args.data_dir, args.suite)
    sidecars: list[dict | None] = [None] * len(frames)
    found = 0
    started = time.time()
    suite_base = SUITE_ID[args.suite] * 1_000_000_000

    for ep_idx, episode in enumerate(dataset):
        if ep_idx not in by_episode:
            continue
        steps = list(episode["steps"])
        for fi, row in by_episode[ep_idx]:
            step_index = int(row["frame_index"])
            raw, norm, valid = action_chunk(steps, step_index, args.horizon, args.action_dim, mean, std)
            dataset_index = int(suite_base + ep_idx * 10_000 + step_index)
            sidecars[fi] = {
                "dataset_index": dataset_index,
                "suite": args.suite,
                "dataset_name": dataset_name,
                "rlds_path": dataset_path,
                "episode_index": int(ep_idx),
                "episode_id": int(ep_idx),
                "step_index": step_index,
                "episode_num_steps": int(len(steps)),
                "sample_rank_in_episode": int(row.get("frame_rank", fi)),
                "sampling_reason": row.get("sampling_reason", "unknown"),
                "target_count": int(row.get("target_count", 0)),
                "actual_count": int(row.get("actual_count", 0)),
                "short_trajectory": bool(row.get("short_trajectory", False)),
                "expert_action_raw": raw,
                "expert_action_norm": norm,
                "expert_action_valid_mask": valid,
                "action_seed": int(dataset_index % (2**31 - 1)),
            }
            found += 1
        if found and found % 5000 == 0:
            rate = found / max(time.time() - started, 1e-6)
            print(f"[ACTION_SIDECAR] {args.suite} {found}/{len(frames)} {rate:.1f} f/s", flush=True)

    missing = [i for i, row in enumerate(sidecars) if row is None]
    if missing:
        raise RuntimeError(f"{args.suite}: missing {len(missing)} action sidecars; first={missing[:10]}")

    shard_infos = []
    for shard_idx in range(0, len(sidecars), args.shard_size):
        records = sidecars[shard_idx : shard_idx + args.shard_size]
        name = f"action_shard_{len(shard_infos):04d}.pkl"
        atomic_pickle(out / name, records)
        shard_infos.append({"file": name, "num_records": len(records)})

    summary = {
        "schema_version": "pi05_stageaware_action_sidecars_v1",
        "suite": args.suite,
        "num_records": len(sidecars),
        "num_shards": len(shard_infos),
        "shard_size": int(args.shard_size),
        "horizon": int(args.horizon),
        "action_dim": int(args.action_dim),
        "dataset_name": dataset_name,
        "rlds_path": dataset_path,
        "elapsed_s": time.time() - started,
        "shards": shard_infos,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[ACTION_SIDECAR_DONE] {args.suite}: {len(sidecars)} records -> {out}", flush=True)


if __name__ == "__main__":
    main()
