#!/usr/bin/env python3
"""PI0.5 WebSocket eval client for LIBERO online evaluation."""

import argparse, json, logging, os, sys, time
from pathlib import Path
import numpy as np
import websocket

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("pi05_eval")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--task_suite_name", required=True)
    p.add_argument("--num_trials_per_task", type=int, default=50)
    p.add_argument("--output_dir", default="outputs/pi05_eval")
    p.add_argument("--run_name", required=True)
    p.add_argument("--max_steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    out_dir = Path(args.output_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Import msgpack for PI0.5 protocol ──
    try:
        import msgpack_numpy
    except ImportError:
        log.error("msgpack_numpy required. Install: pip install msgpack-numpy")
        sys.exit(1)

    ws_url = f"ws://{args.host}:{args.port}"
    log.info(f"Connecting to {ws_url}")

    # ── Load LIBERO benchmark ──
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    n_tasks = task_suite.n_tasks

    rng = np.random.RandomState(args.seed)
    total_success, total_episodes = 0, 0
    chunk_timings = []

    for task_id in range(n_tasks):
        bddl_file = task_suite.get_task_bddl_file_path(task_id)
        init_states = task_suite.get_task_init_states(task_id)
        env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=224,
            camera_widths=224,
        )
        env.seed(args.seed)
        task_success = 0

        for trial in range(args.num_trials_per_task):
            obs = env.reset()
            env.step(np.zeros(7))  # initial null action
            t0 = time.perf_counter()

            for step in range(args.max_steps):
                # PI0.5 Libero expects:
                # {"observation/image": ndarray, "observation/wrist_image": ndarray,
                #  "observation/state": ndarray, "prompt": str}
                obs_dict = {
                    "observation/image": obs.get("agentview_image",
                        obs.get("image", np.zeros((224,224,3), dtype=np.uint8))),
                    "observation/wrist_image": obs.get("robot0_eye_in_hand_image",
                        obs.get("wrist_image", np.zeros((224,224,3), dtype=np.uint8))),
                    "observation/state": np.concatenate([
                        obs.get("robot0_eef_pos", np.zeros(3)),
                        obs.get("robot0_eef_quat", np.zeros(4)),
                        obs.get("robot0_gripper_qpos", np.zeros(2)),
                    ]).astype(np.float32),
                    "prompt": getattr(env, "language_instruction", obs.get("prompt", "")),
                }

                # Send to PI0.5 server via msgpack
                ws = websocket.create_connection(ws_url, timeout=30)
                ws.recv()  # skip metadata
                ws.send_binary(msgpack_numpy.packb(obs_dict))
                response_raw = ws.recv()
                ws.close()

                action_data = msgpack_numpy.unpackb(response_raw)
                action = np.array(action_data.get("actions", np.zeros(7)), dtype=np.float32)
                if action.ndim == 2:
                    action = action[0]  # first action in chunk

                obs, reward, done, info = env.step(action)
                if step >= args.max_steps - 1:
                    done = True
                if done:
                    break

            total_episodes += 1
            chunk_timings.append((time.perf_counter() - t0) * 1000.0)
            success = int(env._check_success())
            task_success += success
            total_success += success
            log.info(f"task {task_id} trial {trial}: success={success} ({task_success}/{trial+1})")

            env.close()

        log.info(f"task {task_id} done: {task_success}/{args.num_trials_per_task}")

    # ── Write summary ──
    rate = total_success / total_episodes if total_episodes > 0 else 0
    summary = {
        "args": vars(args),
        "total_episodes": total_episodes,
        "total_successes": total_success,
        "success_rate": rate,
        "chunk_timing_mean": {
            "client_roundtrip_ms": float(np.mean(chunk_timings)) if chunk_timings else 0,
        },
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info(f"DONE: {total_success}/{total_episodes} = {rate:.4f}")
    log.info(f"Summary: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
