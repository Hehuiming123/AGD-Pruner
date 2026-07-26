#!/usr/bin/env python3
"""Export raw observation dicts for manifest frames (project env, CPU only).

Reads manifest_{suite}.jsonl, extracts observations from RLDS, saves as
sharded pickle files that the openpi venv can read without TensorFlow.

Usage: python export_rlds_frame_obs.py --suite libero_spatial
"""
import argparse, json, pickle, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "openvla-oft"))
from causal_pruning.common.rlds_utils import iter_rlds_episodes, extract_step_payload

SHARD_SIZE = 500  # frames per shard


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True)
    p.add_argument("--manifest_dir", default=f"{ROOT}/outputs/pi05_pruning/cache_pi05_stageaware")
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    args = p.parse_args()

    out = Path(args.manifest_dir) / args.suite
    out.mkdir(parents=True, exist_ok=True)

    # Read manifest
    manifest_path = Path(args.manifest_dir) / f"manifest_{args.suite}.jsonl"
    frames = []
    with open(manifest_path) as f:
        for line in f:
            frames.append(json.loads(line))
    print(f"[{args.suite}] Loaded {len(frames)} manifest entries", flush=True)

    # Group by episode_id for efficient RLDS access
    from collections import defaultdict
    ep_frames = defaultdict(list)
    for fi, fr in enumerate(frames):
        ep_frames[fr["episode_id"]].append((fi, fr["frame_index"]))

    # Iterate RLDS and extract observations
    _, _, ds = iter_rlds_episodes(Path(args.data_dir), args.suite)
    shard_data = [None] * len(frames)  # sparse array
    found = 0
    t0 = time.perf_counter()

    for ep_idx, ep in enumerate(ds):
        if ep_idx not in ep_frames: continue
        try: steps = list(ep["steps"])
        except: continue
        T = len(steps)

        for fi, frame_idx in ep_frames[ep_idx]:
            if frame_idx >= T: continue
            try: payload = extract_step_payload(steps[int(frame_idx)])
            except: continue
            if payload is None: continue
            shard_data[fi] = {
                "images": [payload["images"][0], payload["images"][1]],
                "state": np.asarray(payload["state"], dtype=np.float32)[:8],
                "instruction": payload["instruction"],
                "frame_index": int(frame_idx),
                "episode_id": ep_idx,
                "suite": args.suite,
                "sampling_reason": frames[fi]["sampling_reason"],
            }
            found += 1
        if found % 2000 == 0:
            print(f"[{args.suite}] {found}/{len(frames)} extracted "
                  f"({found/(time.perf_counter()-t0):.0f} f/s)", flush=True)

    # Save as sharded pickle
    shard_idx = 0; cur = []
    for i, obs in enumerate(shard_data):
        if obs is None:
            print(f"  WARNING: frame {i} missing observation", flush=True)
            continue
        cur.append(obs)
        if len(cur) >= SHARD_SIZE:
            with open(out / f"obs_shard_{shard_idx:04d}.pkl", "wb") as f:
                pickle.dump(cur, f, protocol=pickle.HIGHEST_PROTOCOL)
            shard_idx += 1; cur = []
    if cur:
        with open(out / f"obs_shard_{shard_idx:04d}.pkl", "wb") as f:
            pickle.dump(cur, f, protocol=pickle.HIGHEST_PROTOCOL)

    elapsed = time.perf_counter() - t0
    print(f"\n[DONE] {args.suite}: {found}/{len(frames)} frames in {elapsed:.0f}s "
          f"({found/elapsed:.0f} f/s) -> {out}/obs_shard_*.pkl", flush=True)


if __name__ == "__main__":
    main()
