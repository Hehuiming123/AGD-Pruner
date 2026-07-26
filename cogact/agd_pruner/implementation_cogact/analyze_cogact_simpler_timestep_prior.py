#!/usr/bin/env python3
"""Diagnose the representative DDIM step for CogACT V1 visual sensitivity.

This mirrors the PI0.5 timestep-prior diagnostic, but targets the CogACT
SIMPLER/Google-Robot path and uses only V1 because no expert actions are
required.  For each sampled Fractal/RT-1 frame, the script runs the official
CogACT DDIM-10 inference chain, records the current action latent at each
denoising step, and scores projected visual tokens with:

    V1 = || d mean(eps_pred^2) / d visual_token ||_2

Each single-step ranking is compared against the per-frame average ranking over
all DDIM steps.  The main figure is the Top-30% overlap vs normalized denoising
step, matching the PI0.5 diagnostic's first panel.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_datasets as tfds
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
COGACT_ROOT = ROOT / "openvla-oft" / "CogACT"
for path in (ROOT, COGACT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from vla import load_vla  # noqa: E402
from code_for_analysis.cogact_pruning.generate_cogact_fractal_uniform_labels import (  # noqa: E402
    ProjectorHook,
    prepare_inputs,
    sample_indices,
    sample_stageaware_google_robot,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/CogACT-Base/checkpoints/CogACT-Base.pt")
    p.add_argument("--output_dir", default=f"{ROOT}/outputs/cogact_simpler/timestep_diag_v1")
    p.add_argument("--tfds_builder_dir", default="data/fractal20220817_data")
    p.add_argument("--tfds_name", default="fractal20220817_data:0.1.0")
    p.add_argument("--tfds_data_dir", default="gs://gresearch/robotics")
    p.add_argument("--max_frames", type=int, default=12)
    p.add_argument("--max_episodes", type=int, default=64)
    p.add_argument("--frames_per_episode", type=int, default=2)
    p.add_argument("--sampling_strategy", choices=["uniform", "stageaware"], default="uniform")
    p.add_argument("--uniform_frames", type=int, default=2)
    p.add_argument("--event_frames", type=int, default=1)
    p.add_argument("--ddim_steps", type=int, default=10)
    p.add_argument("--cfg_scale", type=float, default=1.5)
    p.add_argument("--keep_ratio", type=float, default=0.3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def topk_overlap(ref_scores: np.ndarray, test_scores: np.ndarray, keep_ratio: float) -> float:
    n = int(ref_scores.size)
    k = max(1, int(n * keep_ratio))
    ref_idx = set(np.argpartition(-ref_scores, k - 1)[:k])
    test_idx = set(np.argpartition(-test_scores, k - 1)[:k])
    return float(len(ref_idx & test_idx) / k)


def spearman_r(a: np.ndarray, b: np.ndarray) -> float:
    ar = np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(np.float64)
    br = np.argsort(np.argsort(b, kind="stable"), kind="stable").astype(np.float64)
    ar -= ar.mean()
    br -= br.mean()
    denom = np.sqrt(np.sum(ar * ar) * np.sum(br * br))
    if denom <= 0:
        return float("nan")
    return float(np.sum(ar * br) / denom)


def load_frames(args: argparse.Namespace) -> list[dict[str, Any]]:
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass

    if args.tfds_builder_dir:
        ds = tfds.builder_from_directory(args.tfds_builder_dir).as_dataset(split="train", shuffle_files=False)
    else:
        ds = tfds.load(args.tfds_name, data_dir=args.tfds_data_dir, split="train", shuffle_files=False)

    frames: list[dict[str, Any]] = []
    for ep_idx, episode in enumerate(ds):
        if ep_idx >= args.max_episodes or len(frames) >= args.max_frames:
            break
        steps = list(episode["steps"].as_numpy_iterator())
        if not steps:
            continue
        if args.sampling_strategy == "stageaware":
            sampled = sample_stageaware_google_robot(
                steps,
                uniform_frames=args.uniform_frames,
                event_frames=args.event_frames,
            )
            indices = [int(x.index) for x in sampled]
            reasons = {int(x.index): x.reason for x in sampled}
        else:
            indices = [int(x) for x in sample_indices(len(steps), args.frames_per_episode)]
            reasons = {int(x): "uniform" for x in indices}

        instruction = steps[0]["observation"]["natural_language_instruction"].decode("utf-8")
        for frame_idx in indices:
            if len(frames) >= args.max_frames:
                break
            step = steps[min(frame_idx, len(steps) - 1)]
            frames.append(
                {
                    "episode_index": int(ep_idx),
                    "frame_index": int(frame_idx),
                    "sampling_reason": reasons.get(int(frame_idx), "uniform"),
                    "instruction": instruction,
                    "image": Image.fromarray(step["observation"]["image"]),
                }
            )
    return frames


def _make_cfg_inputs(vla, cognition: torch.Tensor, noise: torch.Tensor, cfg_scale: float):
    using_cfg = cfg_scale > 1.0
    if not using_cfg:
        return noise, vla.action_model.net.forward, {"z": cognition}

    uncondition = vla.action_model.net.z_embedder.uncondition
    uncondition = uncondition.unsqueeze(0).expand(cognition.shape[0], 1, -1)
    z = torch.cat([cognition, uncondition.to(cognition.dtype)], dim=0)
    noise_pair = torch.cat([noise, noise], dim=0)
    return noise_pair, vla.action_model.net.forward_with_cfg, {"z": z, "cfg_scale": cfg_scale}


def compute_v1_scores_across_ddim_steps(
    vla,
    hook: ProjectorHook,
    image: Image.Image,
    instruction: str,
    *,
    ddim_steps: int,
    cfg_scale: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[int]]:
    vla.zero_grad(set_to_none=True)
    hook.tensor = None
    input_ids, pixel_values = prepare_inputs(vla, image, instruction)

    autocast_dtype = vla.vlm.llm_backbone.half_precision_dtype
    with torch.autocast("cuda", dtype=autocast_dtype, enabled=vla.vlm.enable_mixed_precision_training):
        output = vla.vlm(
            input_ids=input_ids,
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )
        cognition = output.hidden_states[-1][:, -1, :].unsqueeze(1)

    if hook.tensor is None:
        raise RuntimeError("projector hook did not capture visual tokens")
    projected = hook.tensor
    model_dtype = next(vla.action_model.net.parameters()).dtype
    cognition = cognition.to(model_dtype)

    if vla.action_model.ddim_diffusion is None or len(vla.action_model.ddim_diffusion.timestep_map) != ddim_steps:
        vla.action_model.create_ddim(ddim_step=ddim_steps)
    ddim = vla.action_model.ddim_diffusion
    timestep_map = list(ddim.timestep_map)

    gen = torch.Generator(device=cognition.device)
    gen.manual_seed(int(seed))
    noise = torch.randn(
        cognition.shape[0],
        vla.future_action_window_size + 1,
        vla.action_model.in_channels,
        device=cognition.device,
        dtype=model_dtype,
        generator=gen,
    )
    img, sample_fn, model_kwargs = _make_cfg_inputs(vla, cognition, noise, cfg_scale)

    rows: list[dict[str, Any]] = []
    for step_number, respaced_idx in enumerate(range(ddim.num_timesteps - 1, -1, -1), start=1):
        t_respaced = torch.full((img.shape[0],), int(respaced_idx), device=img.device, dtype=torch.long)
        t_original = int(timestep_map[int(respaced_idx)])

        if cfg_scale > 1.0:
            eps = sample_fn(img.detach(), t_respaced, **model_kwargs)
            eps_for_obj = eps[: cognition.shape[0]]
        else:
            eps = sample_fn(img.detach(), torch.full((cognition.shape[0],), t_original, device=img.device, dtype=torch.long), cognition)
            eps_for_obj = eps

        obj_v1 = eps_for_obj.pow(2).mean()
        grad_v1 = torch.autograd.grad(obj_v1, projected, retain_graph=True)[0]
        score = grad_v1.detach().float().norm(dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
        rows.append(
            {
                "step": int(step_number),
                "t_norm": float(step_number / ddim_steps),
                "respaced_t": int(respaced_idx),
                "diffusion_t": int(t_original),
                "score": score,
                "energy": float(score.sum()),
            }
        )

        with torch.no_grad():
            out = ddim.ddim_sample(
                sample_fn,
                img.detach(),
                t_respaced,
                clip_denoised=False,
                model_kwargs=model_kwargs,
                eta=0.0,
            )
            img = out["sample"].detach()
    return rows, timestep_map


def plot_summary(summary: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(7.2, 5.2))
    plt.plot(
        summary["t_norm"],
        summary["topk_v1_mean"],
        marker="o",
        linewidth=2.0,
        label="cogact_simpler_v1",
    )
    plt.title("Top-K Overlap vs Timestep")
    plt.xlabel("Timestep t")
    plt.ylabel("Top-30% Overlap")
    plt.xticks(summary["t_norm"])
    plt.ylim(0.75, 1.00)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(vars(args), indent=2), flush=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    frames = load_frames(args)
    if not frames:
        raise RuntimeError("No frames sampled")
    print(f"[data] sampled {len(frames)} frames", flush=True)

    vla = load_vla(
        args.ckpt,
        load_for_training=False,
        action_model_type="DiT-B",
        future_action_window_size=15,
        action_dim=7,
    )
    vla.vlm = vla.vlm.to(torch.bfloat16)
    vla = vla.to(args.device).eval()
    hook = ProjectorHook(vla.vlm.projector)

    detail_rows: list[dict[str, Any]] = []
    raw_scores: dict[tuple[int, int], np.ndarray] = {}
    started = time.time()
    timestep_map: list[int] | None = None
    try:
        for frame_id, frame in enumerate(frames):
            step_scores, timestep_map = compute_v1_scores_across_ddim_steps(
                vla,
                hook,
                frame["image"],
                frame["instruction"],
                ddim_steps=args.ddim_steps,
                cfg_scale=args.cfg_scale,
                seed=args.seed + frame_id * 1009,
            )
            ref = np.mean([x["score"] for x in step_scores], axis=0)
            for item in step_scores:
                score = item["score"]
                topk = topk_overlap(ref, score, args.keep_ratio)
                rho = spearman_r(ref, score)
                row = {
                    "frame": int(frame_id),
                    "episode_index": int(frame["episode_index"]),
                    "frame_index": int(frame["frame_index"]),
                    "sampling_reason": frame["sampling_reason"],
                    "instruction": frame["instruction"],
                    "step": item["step"],
                    "t_norm": item["t_norm"],
                    "respaced_t": item["respaced_t"],
                    "diffusion_t": item["diffusion_t"],
                    "topk_v1": topk,
                    "spearman_v1": rho,
                    "energy": item["energy"],
                }
                detail_rows.append(row)
                raw_scores[(frame_id, item["step"])] = score
            elapsed = time.time() - started
            print(f"[frame] {frame_id + 1}/{len(frames)} {elapsed / (frame_id + 1):.1f}s/frame", flush=True)
    finally:
        hook.close()

    df = pd.DataFrame(detail_rows)
    detail_csv = out / "timestep_diag_cogact_simpler_v1.csv"
    df.to_csv(detail_csv, index=False)
    summary = (
        df.groupby(["step", "t_norm", "respaced_t", "diffusion_t"])
        .agg(
            topk_v1_mean=("topk_v1", "mean"),
            topk_v1_std=("topk_v1", "std"),
            spearman_v1_mean=("spearman_v1", "mean"),
            energy_mean=("energy", "mean"),
        )
        .reset_index()
    )
    summary_csv = out / "summary_cogact_simpler_v1.csv"
    summary.to_csv(summary_csv, index=False)
    fig_path = out / "cogact_simpler_v1_topk_overlap_vs_timestep.png"
    plot_summary(summary, fig_path)

    best = summary.loc[summary["topk_v1_mean"].idxmax()].to_dict()
    manifest = {
        "schema_version": "cogact_simpler_v1_timestep_prior_v1",
        "output_dir": str(out),
        "num_frames": int(len(frames)),
        "ddim_steps": int(args.ddim_steps),
        "ddim_timestep_map_ascending": timestep_map,
        "ddim_timestep_map_generation_order": list(reversed(timestep_map or [])),
        "cfg_scale": float(args.cfg_scale),
        "keep_ratio": float(args.keep_ratio),
        "best": best,
        "elapsed_s": time.time() - started,
        "files": {
            "detail_csv": str(detail_csv),
            "summary_csv": str(summary_csv),
            "figure": str(fig_path),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[done]", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
