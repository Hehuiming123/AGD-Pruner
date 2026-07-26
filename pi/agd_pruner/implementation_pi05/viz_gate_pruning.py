#!/usr/bin/env python3
"""Visualize Gate V1 pruning mask on LIBERO rollout images.

Uses the official OpenPI client library to communicate with the pruning server.
"""
import argparse, os, sys
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "openpi" / "src"))
sys.path.insert(0, str(ROOT / "openpi" / "packages" / "openpi-client" / "src"))

from openpi_client import websocket_client_policy
from openpi_client import msgpack_numpy

from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv


def _quat2axisangle(quat):
    """Convert quaternion to axis-angle representation."""
    w, x, y, z = quat[0], quat[1], quat[2], quat[3]
    norm = np.sqrt(x*x + y*y + z*z)
    if norm < 1e-8:
        return np.zeros(3)
    axis = np.array([x, y, z]) / norm
    angle = 2 * np.arctan2(norm, w)
    return axis * angle


def render_overlay(image, mask, patch=16):
    """Green=kept, Red=pruned overlay on image."""
    img = np.asarray(image).copy()
    h, w = img.shape[:2]
    n_h, n_w = h // patch, w // patch
    n = n_h * n_w
    mask = np.asarray(mask, dtype=bool).reshape(-1)[:n]
    for i in range(min(n, mask.size)):
        r, c = i // n_w, i % n_w
        y1, y2 = r * patch, (r + 1) * patch
        x1, x2 = c * patch, (c + 1) * patch
        color = (0, 200, 0) if mask[i] else (200, 0, 0)
        alpha = 0.35
        img[y1:y2, x1:x2] = (img[y1:y2, x1:x2] * (1 - alpha) + np.array(color, dtype=np.float32) * alpha).astype(np.uint8)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task_id", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=15)
    p.add_argument("--output_dir", default="../outputs/pi05_pruning/online_eval/gate_v1/viz")
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir(parents=True, exist_ok=True)

    # LIBERO env
    bm = benchmark.get_benchmark_dict()
    suite = bm[args.suite]()
    bddl = suite.get_task_bddl_file_path(args.task_id)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=224, camera_widths=224)
    env.seed(7)
    obs = env.reset()
    env.step(np.zeros(7))
    instr = getattr(env, "language_instruction", "")
    print(f"Suite={args.suite} task={args.task_id}: {instr}")

    # Connect via official client
    client = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=args.port)
    print(f"Connected to port {args.port}")

    step = 0
    done = False

    while step < args.max_steps and not done:
        # Build observation in the same format as the official eval client
        img = obs["agentview_image"]
        wrist_img = obs["robot0_eye_in_hand_image"]
        element = {
            "observation/image": img,
            "observation/wrist_image": wrist_img,
            "observation/state": np.concatenate([
                obs["robot0_eef_pos"],
                _quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            ]).astype(np.float32),
            "prompt": instr,
        }

        result = client.infer(element)
        action = np.array(result["actions"], dtype=np.float32)
        if action.ndim == 2:
            action = action[0]

        pinfo = result.get("pruning_info", {})
        if "visual_keep_mask" in pinfo:
            agent_mask = pinfo["visual_keep_mask"][:196]
            wrist_mask = pinfo["visual_keep_mask"][196:392] if len(pinfo["visual_keep_mask"]) > 196 else np.ones(196, dtype=bool)

            agent_viz = render_overlay(img, agent_mask)
            wrist_viz = render_overlay(wrist_img, wrist_mask)

            n_kept = pinfo.get("num_visual_kept", "?")
            n_vis = pinfo.get("num_visual_tokens", "?")
            pct = n_kept / max(n_vis, 1) * 100
            ms = pinfo.get("selector_overhead_ms", "?")
            prefix_before = pinfo.get("prefix_len_before", "?")
            prefix_after = pinfo.get("prefix_len_after", "?")

            cv2.putText(agent_viz, f"step={step} kept={n_kept}/{n_vis} ({pct:.0f}%) gate={ms:.1f}ms",
                       (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

            cv2.imwrite(str(out / "frames" / f"step{step:02d}_agent.jpg"), agent_viz)
            cv2.imwrite(str(out / "frames" / f"step{step:02d}_wrist.jpg"), wrist_viz)

            print(f"step={step}: kept={n_kept}/{n_vis} ({pct:.0f}%) prefix={prefix_before}->{prefix_after} gate_ms={ms}")

        obs, reward, done, info = env.step(action)
        step += 1

    env.close()
    try:
        client._ws.close()
    except Exception:
        pass
    print(f"\nFrames saved to {out}/frames/")
    print(f"Open {out}/frames/step00_agent.jpg to see the pruning overlay.")


if __name__ == "__main__":
    main()
