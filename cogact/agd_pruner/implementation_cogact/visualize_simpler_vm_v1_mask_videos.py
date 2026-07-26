#!/usr/bin/env python3
"""Dense CogACT SIMPLER Visual Matching V1 mask videos.

This is the dense/video companion to visualize_simpler_vm_v1_masks.py. It runs
online SIMPLER rollouts, saves raw full videos, samples frames across the full
trajectory, computes full-DDIM V1 visual-token gradients, and writes
original|mask videos with pure global top-k selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image


STARVLA_ROOT = Path("..")
SIMPLER_ROOT = Path("sim_cogact")
COGACT_ROOT = STARVLA_ROOT / "openvla-oft" / "CogACT"

for path in (str(STARVLA_ROOT), str(COGACT_ROOT), str(SIMPLER_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from code_for_analysis.cogact_pruning.cogact_full_action_utils import ProjectorHook, stable_int_hash  # noqa: E402
from code_for_analysis.cogact_pruning.visualize_simpler_vm_v1_masks import (  # noqa: E402
    iter_trials,
    render_pair,
    run_rollout,
    safe_filename,
    topk_keep,
    v1_final_action_scores,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/CogACT-Base/checkpoints/CogACT-Base.pt")
    p.add_argument("--tasks", nargs="+", default=["pick", "move", "drawer", "apple"],
                   choices=["pick", "move", "drawer", "apple"])
    p.add_argument("--rollouts_per_task", type=int, default=2)
    p.add_argument("--frame_budget", type=int, default=500,
                   help="Dense gradient frames to sample in this process.")
    p.add_argument("--prune_rates", default="0.70,0.90")
    p.add_argument("--output_dir", default="../outputs/cogact_simpler/vm_v1_mask_videos")
    p.add_argument("--panel_size", type=int, default=256)
    p.add_argument("--mask_alpha", type=float, default=0.82)
    p.add_argument("--separator_width", type=int, default=3)
    p.add_argument("--fps", type=int, default=5)
    p.add_argument("--ddim_steps", type=int, default=10)
    p.add_argument("--cfg_scale", type=float, default=1.5)
    p.add_argument("--base_seed", type=int, default=20260712)
    p.add_argument("--max_episode_steps_override", type=int, default=None)
    p.add_argument("--verbose_steps", action="store_true")
    return p.parse_args()


def uniform_indices(n: int, k: int) -> list[int]:
    if n <= 0 or k <= 0:
        return []
    k = min(n, k)
    if k == 1:
        return [0]
    return sorted(set(int(round(x)) for x in np.linspace(0, n - 1, k)))


def allocate_counts(lengths: list[int], budget: int) -> list[int]:
    if not lengths:
        return []
    budget = max(0, int(budget))
    total = sum(max(0, n) for n in lengths)
    if total <= budget:
        return list(lengths)
    raw = [budget * n / total for n in lengths]
    counts = [max(1, min(n, int(np.floor(x)))) for n, x in zip(lengths, raw)]
    while sum(counts) < budget:
        deficits = [r - c if c < n else -1 for r, c, n in zip(raw, counts, lengths)]
        idx = int(np.argmax(deficits))
        if deficits[idx] < 0:
            break
        counts[idx] += 1
    while sum(counts) > budget:
        idx = int(np.argmax(counts))
        if counts[idx] <= 1:
            break
        counts[idx] -= 1
    return counts


def write_mp4(path: Path, frames: list[np.ndarray | Image.Image], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrs = []
    for frame in frames:
        if isinstance(frame, Image.Image):
            arr = np.asarray(frame.convert("RGB"), dtype=np.uint8)
        else:
            arr = np.asarray(frame, dtype=np.uint8)
            if arr.ndim == 2:
                arr = np.repeat(arr[..., None], 3, axis=-1)
            if arr.shape[-1] == 4:
                arr = arr[..., :3]
        # H.264/yuv420p requires even dimensions. Keep PNGs at the paper-style
        # 515x256, but pad video frames by one edge pixel when needed.
        h, w = arr.shape[:2]
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        arrs.append(arr)
    imageio.mimsave(path, arrs, fps=int(fps), macro_block_size=1)


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    os.chdir(SIMPLER_ROOT)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prune_rates = [float(x) for x in args.prune_rates.split(",") if x.strip()]

    print(f"[mode] selection=global_topk_no_spatial_diversity frame_budget={args.frame_budget}", flush=True)
    print(f"[load] CogACT checkpoint: {args.ckpt}", flush=True)
    from simpler_env.policies.sim_cogact import CogACTInference

    model = CogACTInference(
        saved_model_path=args.ckpt,
        policy_setup="google_robot",
        action_scale=1.0,
        action_model_type="DiT-B",
        cfg_scale=float(args.cfg_scale),
        use_bf16=True,
    )
    hook = ProjectorHook(model.vla.vlm.projector)

    rollouts: list[dict] = []
    try:
        for task in args.tasks:
            for local_idx, (cfg, trial) in enumerate(iter_trials(task, args.ckpt, args.rollouts_per_task)):
                rollout_id = f"{task}_cfg{trial.config_index:03d}_trial{trial.trial_index:03d}_local{local_idx:02d}"
                print(f"[rollout] start {rollout_id} config={trial.config_name}", flush=True)
                t0 = time.time()
                data = run_rollout(
                    model,
                    cfg,
                    trial,
                    verbose_steps=bool(args.verbose_steps),
                    max_episode_steps_override=args.max_episode_steps_override,
                )
                elapsed = time.time() - t0
                data["task"] = task
                data["rollout_id"] = rollout_id
                data["config_name"] = trial.config_name
                data["elapsed_s"] = elapsed
                rollouts.append(data)

                rdir = out_dir / "rollouts" / rollout_id
                raw_video = rdir / "raw_full.mp4"
                write_mp4(raw_video, data["images"], fps=args.fps)
                print(
                    f"[rollout] done {rollout_id} success={data['success']} "
                    f"frames={len(data['images'])} steps={data['steps']} elapsed={elapsed:.1f}s raw={raw_video}",
                    flush=True,
                )

        counts = allocate_counts([len(r["images"]) for r in rollouts], args.frame_budget)
        total_dense = sum(counts)
        print(f"[dense] allocated_frames={counts} total={total_dense}", flush=True)

        metadata_rows: list[dict] = []
        summary_rows: list[dict] = []

        for rollout, count in zip(rollouts, counts):
            rollout_id = rollout["rollout_id"]
            task = rollout["task"]
            images = rollout["images"]
            frame_instructions = rollout["frame_instructions"]
            selected = uniform_indices(len(images), count)
            rdir = out_dir / "rollouts" / rollout_id
            frame_dir = rdir / "frames"
            frame_dir.mkdir(parents=True, exist_ok=True)
            mask_video_frames = {float(pr): [] for pr in prune_rates}

            summary_rows.append(
                {
                    "task": task,
                    "rollout_id": rollout_id,
                    "instruction_final": str(rollout["instruction"]),
                    "success": bool(rollout["success"]),
                    "truncated": bool(rollout["truncated"]),
                    "steps": int(rollout["steps"]),
                    "num_raw_frames": int(len(images)),
                    "num_dense_frames": int(len(selected)),
                    "raw_video": str(rdir / "raw_full.mp4"),
                    "config_name": str(rollout["config_name"]),
                    "elapsed_s": round(float(rollout["elapsed_s"]), 3),
                }
            )

            for j, frame_idx in enumerate(selected):
                frame = images[frame_idx]
                frame_instruction = str(frame_instructions[min(frame_idx, len(frame_instructions) - 1)])
                instr_name = safe_filename(frame_instruction)
                seed = args.base_seed + stable_int_hash(f"{rollout_id}:{frame_idx}:{frame_instruction}", modulo=10_000_000)
                t_grad = time.time()
                scores = v1_final_action_scores(
                    model.vla,
                    hook,
                    frame,
                    frame_instruction,
                    ddim_steps=int(args.ddim_steps),
                    cfg_scale=float(args.cfg_scale),
                    seed=int(seed),
                )
                grad_elapsed = time.time() - t_grad
                Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(
                    frame_dir / f"{j:04d}__frame{frame_idx:04d}__{instr_name}__original.png"
                )

                for prune_rate in prune_rates:
                    keep = topk_keep(scores, prune_rate)
                    prune_pct = int(round(100 * prune_rate))
                    pair = render_pair(
                        frame,
                        keep,
                        panel=int(args.panel_size),
                        sep=int(args.separator_width),
                        alpha=float(args.mask_alpha),
                    )
                    pair_path = frame_dir / f"{j:04d}__frame{frame_idx:04d}__{instr_name}__prune{prune_pct:02d}.png"
                    pair.save(pair_path, dpi=(300, 300))
                    mask_video_frames[float(prune_rate)].append(np.asarray(pair, dtype=np.uint8))
                    metadata_rows.append(
                        {
                            "task": task,
                            "rollout_id": rollout_id,
                            "dense_index": int(j),
                            "frame_index": int(frame_idx),
                            "instruction": frame_instruction,
                            "prune_rate": float(prune_rate),
                            "selection": "global_topk_no_spatial_diversity",
                            "keep_tokens": int(keep.sum()),
                            "num_tokens": int(keep.size),
                            "success": bool(rollout["success"]),
                            "gradient_elapsed_s": round(grad_elapsed, 3),
                            "image_path": str(pair_path),
                        }
                    )

                if (j + 1) % 20 == 0 or (j + 1) == len(selected):
                    print(
                        f"[grad] {rollout_id} {j+1}/{len(selected)} "
                        f"frame={frame_idx} elapsed={grad_elapsed:.2f}s",
                        flush=True,
                    )

            for prune_rate in prune_rates:
                prune_pct = int(round(100 * prune_rate))
                video_path = rdir / f"mask_prune{prune_pct:02d}_global_topk_no_spatial.mp4"
                write_mp4(video_path, mask_video_frames[float(prune_rate)], fps=args.fps)
                print(f"[video] {video_path}", flush=True)

            save_csv(out_dir / "metadata.csv", metadata_rows)
            save_csv(out_dir / "rollouts.csv", summary_rows)
            with (out_dir / "rollouts_all.json").open("w", encoding="utf-8") as f:
                json.dump(summary_rows, f, indent=2, ensure_ascii=False)

        save_csv(out_dir / "metadata.csv", metadata_rows)
        save_csv(out_dir / "rollouts.csv", summary_rows)
        with (out_dir / "rollouts_all.json").open("w", encoding="utf-8") as f:
            json.dump(summary_rows, f, indent=2, ensure_ascii=False)
        print(f"[done] dense_frames={total_dense} mask_rows={len(metadata_rows)} out={out_dir}", flush=True)
    finally:
        hook.close()


if __name__ == "__main__":
    main()
