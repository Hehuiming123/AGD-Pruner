#!/usr/bin/env python3
"""LIBERO client for OpenVLA-OFT pruning HTTP server."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import deque
from pathlib import Path

import imageio
import numpy as np
import requests
import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_image,
    get_libero_wrist_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.openvla_utils import resize_image_for_policy
from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action, set_seed_everywhere
from causal_pruning.common.libero_benchmark_adapter import (
    get_category_mapping,
    get_libero_like_env,
    get_max_steps,
    get_task_suite,
    resolve_benchmark_spec,
)
from prismatic.vla.constants import NUM_ACTIONS_CHUNK


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="http://127.0.0.1:18080")
    p.add_argument("--benchmark_family", default="auto", choices=["auto", "libero", "libero_plus"])
    p.add_argument("--task_suite_name", default="libero_spatial")
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--num_trials_per_task", type=int, default=50)
    p.add_argument("--task_ids", nargs="*", type=int, default=None)
    p.add_argument("--task_start", type=int, default=None)
    p.add_argument("--task_end", type=int, default=None)
    p.add_argument("--num_steps_wait", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--output_dir", default="outputs/openvla_causal_pruning/eval")
    p.add_argument("--run_name", default="openvla_pruning_eval")
    p.add_argument("--save_video", action="store_true")
    return p.parse_args()


def process_action(action):
    return invert_gripper_action(normalize_gripper_action(np.asarray(action, dtype=np.float32), binarize=True))


def summarize_timing(infos):
    if not infos:
        return {}
    keys = [
        "prepare_ms",
        "score_ms",
        "selection_ms",
        "anchor_ms",
        "pruned_ms",
        "overhead_ms",
        "total_server_ms",
        "client_roundtrip_ms",
        "kept_tokens",
        "num_vis_tokens",
        "full_seq_tokens",
        "pruned_seq_tokens",
        "nonvisual_tokens",
    ]
    return {k: float(np.mean([x[k] for x in infos if k in x])) for k in keys if any(k in x for x in infos)}


def main():
    args = parse_args()
    out_dir = Path(args.output_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        force=True,
        handlers=[logging.FileHandler(out_dir / "eval.log", mode="w"), logging.StreamHandler()],
    )
    logging.info("Args: %s", json.dumps(vars(args), indent=2))
    server_metadata = {}
    try:
        server_metadata = requests.get(args.server.rstrip("/") + "/metadata", timeout=30).json()
        logging.info("Server metadata: %s", json.dumps(server_metadata, indent=2))
    except Exception as exc:
        logging.warning("Could not fetch server metadata: %s", exc)
    set_seed_everywhere(args.seed)
    spec = resolve_benchmark_spec(args.task_suite_name, args.benchmark_family, args.max_steps)
    logging.info("Benchmark spec: %s", json.dumps(spec.__dict__, indent=2))
    task_suite = get_task_suite(args.task_suite_name)
    if args.task_ids:
        task_ids = args.task_ids
    else:
        start = 0 if args.task_start is None else int(args.task_start)
        end = int(task_suite.n_tasks) if args.task_end is None else int(args.task_end)
        task_ids = list(range(start, min(end, int(task_suite.n_tasks))))
    max_steps = get_max_steps(args.task_suite_name, args.max_steps)
    category_mapping = get_category_mapping(args.task_suite_name)
    category_stats = {
        category: {"total_count": 0, "success_count": 0}
        for category, _ in sorted(set(category_mapping.values()))
    }
    total_episodes, total_successes = 0, 0
    all_infos = []
    with open(out_dir / "episodes.jsonl", "w", encoding="utf-8") as f:
        for task_id in tqdm.tqdm(task_ids, desc=args.task_suite_name):
            task = task_suite.get_task(task_id)
            env, task_description = get_libero_like_env(task, resolution=256, seed=0)
            initial_states = task_suite.get_task_init_states(task_id)
            task_successes = 0
            for ep_idx in tqdm.tqdm(range(args.num_trials_per_task), desc=f"task{task_id}", leave=False):
                env.reset()
                obs = env.set_init_state(initial_states[ep_idx])
                action_queue = deque(maxlen=NUM_ACTIONS_CHUNK)
                replay, chunk_infos = [], []
                done, t = False, 0
                start = time.perf_counter()
                while t < max_steps + args.num_steps_wait:
                    if t < args.num_steps_wait:
                        obs, _, done, _ = env.step(get_libero_dummy_action("openvla"))
                        t += 1
                        continue
                    img = get_libero_image(obs)
                    wrist = get_libero_wrist_image(obs)
                    replay.append(img)
                    state = np.concatenate(
                        (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                    ).astype(np.float32)
                    if len(action_queue) == 0:
                        payload = {
                            "images": [resize_image_for_policy(img, 224).tolist(), resize_image_for_policy(wrist, 224).tolist()],
                            "instruction": task_description,
                            "state": state.tolist(),
                            "stream_id": f"{args.task_suite_name}:task{task_id}:ep{ep_idx}",
                            "reset_temporal": len(chunk_infos) == 0,
                            "task_id": int(task_id),
                            "episode_idx": int(ep_idx),
                            "step": int(t),
                        }
                        t0 = time.perf_counter()
                        resp = requests.post(args.server.rstrip("/") + "/act", json=payload, timeout=300).json()
                        if "error" in resp:
                            raise RuntimeError(resp["error"])
                        info = resp.get("info", {})
                        info["client_roundtrip_ms"] = (time.perf_counter() - t0) * 1000.0
                        chunk_infos.append(info)
                        all_infos.append(info)
                        action_queue.extend(resp["actions"])
                    action = process_action(action_queue.popleft())
                    obs, _, done, _ = env.step(action.tolist())
                    if done:
                        task_successes += 1
                        total_successes += 1
                        if task_id in category_mapping:
                            category_stats[category_mapping[task_id][0]]["success_count"] += 1
                        break
                    t += 1
                total_episodes += 1
                if task_id in category_mapping:
                    category_stats[category_mapping[task_id][0]]["total_count"] += 1
                rec = {
                    "benchmark_family": spec.family,
                    "suite": args.task_suite_name,
                    "task_id": int(task_id),
                    "task_category": category_mapping.get(task_id, ("", ""))[0],
                    "task_name": category_mapping.get(task_id, ("", ""))[1],
                    "episode_idx": int(ep_idx),
                    "success": bool(done),
                    "episode_seconds": time.perf_counter() - start,
                    "num_chunk_requests": len(chunk_infos),
                    "chunk_timing_mean": summarize_timing(chunk_infos),
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if args.save_video:
                    save_rollout_video(replay, total_episodes, success=done, task_description=task_description, log_file=None)
            logging.info("task %s success: %s/%s", task_id, task_successes, args.num_trials_per_task)
    summary = {
        "args": vars(args),
        "total_episodes": total_episodes,
        "total_successes": total_successes,
        "success_rate": total_successes / max(1, total_episodes),
        "chunk_timing_mean": summarize_timing(all_infos),
        "server_metadata": server_metadata,
        "benchmark_spec": spec.__dict__,
        "category_stats": category_stats,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Final summary: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
