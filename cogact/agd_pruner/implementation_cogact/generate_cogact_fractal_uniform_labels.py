#!/usr/bin/env python3
"""Generate action-gradient token labels for CogACT on Fractal/RT-1 data.

This is intentionally self-contained for the SIMPLER/CogACT pilot:
it streams the official `fractal20220817_data` TFDS builder from GCS or a local
builder directory, samples uniform or stage-aware frames per trajectory, hooks
CogACT's projected visual tokens, and saves V1/V2/V3Mix scores plus visual
feature cache for later Gate training.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import torch
from PIL import Image
from transformers import LlamaTokenizerFast

from prismatic.models.vlms.prismatic import PrismaticVLM
from vla import load_vla

ROOT = Path(__file__).resolve().parents[2]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code_for_analysis.stageaware_sampling import StageAwareFrame  # noqa: E402


def ranknorm(x: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(x)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(len(x), device=x.device, dtype=torch.float32)
    return ranks / max(len(x) - 1, 1)


def sample_indices(length: int, frames_per_episode: int) -> np.ndarray:
    if length <= 0:
        return np.array([], dtype=np.int64)
    n = min(frames_per_episode, length)
    return np.unique(np.linspace(0, length - 1, n, dtype=np.int64))


def _change_scores(actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2:
        actions = actions.reshape(len(actions), -1)
    if actions.shape[1] < 7:
        pad = np.zeros((actions.shape[0], 7 - actions.shape[1]), dtype=np.float32)
        actions = np.concatenate([actions, pad], axis=1)
    motion = np.linalg.norm(np.diff(actions[:, :6], axis=0, prepend=actions[:1, :6]), axis=-1)
    gripper = np.abs(np.diff(actions[:, 6], prepend=actions[:1, 6]))
    v = actions[:, :6] + 1e-8
    vn = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)
    vp = np.roll(vn, 1, axis=0)
    vp[0] = vn[0]
    direction = 1.0 - np.sum(vn * vp, axis=-1)
    return motion.astype(np.float32), gripper.astype(np.float32), direction.astype(np.float32)


def sample_stageaware_google_robot(
    steps: list[dict[str, Any]],
    *,
    uniform_frames: int = 20,
    event_frames: int = 5,
) -> list[StageAwareFrame]:
    """Stage-aware sampling for OXE Google Robot / Fractal trajectories.

    This mirrors the LIBERO stage-aware idea but uses a single generic Google
    Robot budget: 20 uniform frames plus 5 event/key frames.  Event candidates
    come from action-change, gripper-change, and direction-change; if overlaps
    reduce the unique count, backfill uses remaining high-change candidates,
    uniform neighbors, tail frames, and finally evenly spaced leftovers.
    """

    total = len(steps)
    target = min(total, int(uniform_frames) + int(event_frames))
    if target <= 0:
        return []
    actions = np.stack([step_action(s) for s in steps], axis=0).astype(np.float32)
    uniform = set(int(i) for i in sample_indices(total, min(int(uniform_frames), total)))
    motion, gripper, direction = _change_scores(actions)

    event_pool: dict[int, str] = {}
    event_specs = [
        (motion, max(1, int(round(event_frames * 0.4))), "action_change"),
        (gripper, max(1, int(round(event_frames * 0.4))), "gripper_change"),
        (direction, max(1, event_frames - 2 * max(1, int(round(event_frames * 0.4)))), "direction_change"),
    ]
    for scores, n, reason in event_specs:
        for idx in np.argsort(scores)[::-1][: max(n * 4, n)]:
            ii = int(idx)
            if 0 <= ii < total and ii not in event_pool:
                event_pool[ii] = reason
            if sum(1 for r in event_pool.values() if r == reason) >= n:
                break

    selected = sorted(uniform | set(event_pool.keys()))
    used = set(selected)

    if len(selected) > target:
        # Preserve coverage over the whole trajectory before favoring event
        # frames inside each temporal bin.
        kept: set[int] = set()
        bins = np.array_split(np.arange(total), 5)
        per_bin = max(1, target // max(len(bins), 1))
        for b in bins:
            if len(kept) >= target or len(b) == 0:
                continue
            b0, b1 = int(b[0]), int(b[-1])
            cand = [i for i in selected if b0 <= i <= b1]
            cand.sort(key=lambda i: (i not in uniform, i not in event_pool, i))
            for i in cand[:per_bin]:
                kept.add(i)
        for i in selected:
            if len(kept) >= target:
                break
            kept.add(i)
        selected = sorted(kept)[:target]
        used = set(selected)

    def add_candidates(candidates: list[int]) -> None:
        nonlocal selected, used
        for ii in candidates:
            if len(selected) >= target:
                break
            if 0 <= ii < total and ii not in used:
                selected.append(int(ii))
                used.add(int(ii))

    if len(selected) < target:
        combo = motion + gripper + direction
        add_candidates([int(i) for i in np.argsort(combo)[::-1]])
    if len(selected) < target:
        neighbors = []
        for ui in sorted(uniform):
            neighbors.extend([ui + 1, ui - 1, ui + 2, ui - 2])
        add_candidates(neighbors)
    if len(selected) < target:
        tail_start = int(total * 0.7)
        tail = list(np.linspace(tail_start, total - 1, max(1, target - len(selected)) * 2, dtype=int))
        add_candidates([int(i) for i in tail])
    if len(selected) < target:
        remaining = sorted(set(range(total)) - used)
        need = target - len(selected)
        step = max(1, len(remaining) // max(need, 1))
        add_candidates([int(i) for i in remaining[::step]])

    selected = sorted(selected)[:target]
    out: list[StageAwareFrame] = []
    for rank, idx in enumerate(selected):
        if idx in uniform:
            reason = "uniform"
        elif idx in event_pool:
            reason = event_pool[idx]
        else:
            reason = "backfill"
        out.append(
            StageAwareFrame(
                index=int(idx),
                reason=reason,
                rank=int(rank),
                target_count=int(target),
                actual_count=int(len(selected)),
                short_trajectory=bool(len(selected) < int(uniform_frames) + int(event_frames)),
            )
        )
    return out


def step_action(step: dict[str, Any]) -> np.ndarray:
    act = step["action"]
    gripper = act.get("gripper_closedness_action", np.zeros((1,), dtype=np.float32))
    return np.concatenate(
        [
            np.asarray(act["world_vector"], dtype=np.float32),
            np.asarray(act["rotation_delta"], dtype=np.float32),
            np.asarray(gripper, dtype=np.float32),
        ],
        axis=0,
    )


def expert_chunk(steps: list[dict[str, Any]], start: int, horizon: int) -> np.ndarray:
    chunk = [step_action(steps[min(start + i, len(steps) - 1)]) for i in range(horizon)]
    return np.stack(chunk, axis=0).astype(np.float32)


def normalize_actions(actions: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    q01 = np.asarray(stats["q01"], dtype=np.float32)
    q99 = np.asarray(stats["q99"], dtype=np.float32)
    mask = np.asarray(stats.get("mask", np.ones_like(q01, dtype=bool)), dtype=bool)
    denom = np.maximum(q99 - q01, 1e-6)
    norm = 2.0 * (actions - q01) / denom - 1.0
    norm = np.where(mask, norm, actions)
    return np.clip(norm, -1.0, 1.0).astype(np.float32)


class ProjectorHook:
    def __init__(self, module: torch.nn.Module):
        self.tensor: torch.Tensor | None = None
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.tensor = output.detach().requires_grad_(True)
        self.tensor.retain_grad()
        return self.tensor

    def close(self):
        self.handle.remove()


def prepare_inputs(vla, image: Image.Image, instruction: str):
    image_transform = vla.vlm.vision_backbone.image_transform
    tokenizer = vla.vlm.llm_backbone.tokenizer

    prompt_builder = vla.vlm.get_prompt_builder()
    prompt_builder.add_turn(role="human", message=f"What action should the robot take to {instruction.lower()}?")
    prompt_text = prompt_builder.get_prompt()
    input_ids = tokenizer(prompt_text, truncation=True, return_tensors="pt").input_ids.to(vla.vlm.device)
    if not isinstance(tokenizer, LlamaTokenizerFast):
        raise ValueError(f"Unsupported tokenizer type: {type(tokenizer)}")
    suffix = torch.tensor([[29871, 2]], dtype=torch.long, device=vla.vlm.device)
    input_ids = torch.cat((input_ids, suffix), dim=1)

    pixel_values = image_transform(image)
    if isinstance(pixel_values, torch.Tensor):
        pixel_values = pixel_values[None, ...].to(vla.vlm.device)
    else:
        pixel_values = {k: v[None, ...].to(vla.vlm.device) for k, v in pixel_values.items()}
    return input_ids, pixel_values


def compute_scores(
    vla,
    hook: ProjectorHook,
    image: Image.Image,
    instruction: str,
    expert_norm: np.ndarray,
    diffusion_t: int,
):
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

    assert hook.tensor is not None
    projected = hook.tensor
    model_dtype = next(vla.action_model.net.parameters()).dtype
    cognition = cognition.to(model_dtype)
    batch = cognition.shape[0]
    torch.manual_seed(0)
    expert_t = torch.as_tensor(expert_norm, device=cognition.device, dtype=model_dtype).unsqueeze(0)
    expert_t = expert_t[:, : vla.future_action_window_size + 1, :]
    noise = torch.randn_like(expert_t)
    timestep = torch.full(
        (batch,),
        int(diffusion_t),
        device=cognition.device,
        dtype=torch.long,
    ).clamp_(0, vla.action_model.diffusion.num_timesteps - 1)
    noisy_action = vla.action_model.diffusion.q_sample(expert_t, timestep, noise)
    noise_pred = vla.action_model.net(noisy_action, timestep, cognition)

    obj_v1 = noise_pred.pow(2).mean()
    grad_v1 = torch.autograd.grad(obj_v1, projected, retain_graph=True)[0]
    obj_v2 = (noise_pred - noise).pow(2).mean()
    grad_v2 = torch.autograd.grad(obj_v2, projected, retain_graph=False)[0]

    score_v1 = grad_v1.detach().float().norm(dim=-1).squeeze(0)
    score_v2 = grad_v2.detach().float().norm(dim=-1).squeeze(0)
    score_v3 = 0.5 * ranknorm(score_v1) + 0.5 * ranknorm(score_v2)
    return {
        "visual_features": projected.detach().float().cpu().numpy().astype(np.float16),
        "v1": score_v1.cpu().numpy().astype(np.float32),
        "v2": score_v2.cpu().numpy().astype(np.float32),
        "v3mix": score_v3.cpu().numpy().astype(np.float32),
        "expert_norm": expert_norm.astype(np.float32),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/CogACT-Base")
    parser.add_argument("--output_dir", default="../outputs/cogact_simpler/labels/fractal_uniform_v3mix")
    parser.add_argument("--max_episodes", type=int, default=1000)
    parser.add_argument("--frames_per_episode", type=int, default=20)
    parser.add_argument("--sampling_strategy", choices=["uniform", "stageaware"], default="uniform")
    parser.add_argument("--uniform_frames", type=int, default=20)
    parser.add_argument("--event_frames", type=int, default=5)
    parser.add_argument("--max_labels", type=int, default=20000)
    parser.add_argument("--flush_every", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start_episode", type=int, default=0)
    parser.add_argument("--episode_stride", type=int, default=1)
    parser.add_argument("--episode_offset", type=int, default=0)
    parser.add_argument("--tfds_name", default="fractal20220817_data:0.1.0")
    parser.add_argument("--tfds_data_dir", default="gs://gresearch/robotics")
    parser.add_argument("--tfds_builder_dir", default="")
    parser.add_argument("--diffusion_t", type=int, default=30)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(vars(args), indent=2), flush=True)
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass

    vla = load_vla(
        args.ckpt,
        load_for_training=False,
        action_model_type="DiT-B",
        future_action_window_size=15,
        action_dim=7,
    )
    vla.vlm = vla.vlm.to(torch.bfloat16)
    vla = vla.to(args.device).eval()
    action_stats = vla.get_action_stats("fractal20220817_data")["action"] if "action" in vla.get_action_stats("fractal20220817_data") else vla.get_action_stats("fractal20220817_data")

    hook = ProjectorHook(vla.vlm.projector)
    if args.tfds_builder_dir:
        ds = tfds.builder_from_directory(args.tfds_builder_dir).as_dataset(split="train", shuffle_files=False)
    else:
        ds = tfds.load(args.tfds_name, data_dir=args.tfds_data_dir, split="train", shuffle_files=False)

    buffer = []
    summaries = []
    manifest_rows = []
    reason_counts: dict[str, int] = {}
    written = 0
    episodes_seen = 0
    episodes_used = 0
    t0 = time.time()
    try:
        for ep_idx, episode in enumerate(ds):
            if ep_idx < args.start_episode:
                continue
            if args.episode_stride > 1 and ((ep_idx - args.episode_offset) % args.episode_stride) != 0:
                continue
            if episodes_used >= args.max_episodes:
                break
            episodes_seen += 1
            steps = list(episode["steps"].as_numpy_iterator())
            episodes_used += 1
            if args.sampling_strategy == "stageaware":
                sampled = sample_stageaware_google_robot(
                    steps,
                    uniform_frames=args.uniform_frames,
                    event_frames=args.event_frames,
                )
            else:
                idxs = sample_indices(len(steps), args.frames_per_episode)
                sampled = [
                    StageAwareFrame(
                        index=int(i),
                        reason="uniform",
                        rank=int(rank),
                        target_count=int(len(idxs)),
                        actual_count=int(len(idxs)),
                        short_trajectory=bool(len(idxs) < args.frames_per_episode),
                    )
                    for rank, i in enumerate(idxs)
                ]
            instruction = steps[0]["observation"]["natural_language_instruction"].decode("utf-8")
            for frame in sampled:
                frame_idx = int(frame.index)
                step = steps[int(frame_idx)]
                image = Image.fromarray(step["observation"]["image"])
                expert = expert_chunk(steps, int(frame_idx), horizon=16)
                expert_norm = normalize_actions(expert, action_stats)
                scores = compute_scores(vla, hook, image, instruction, expert_norm, args.diffusion_t)
                row = {
                    "dataset": "fractal20220817_data",
                    "episode_index": int(ep_idx),
                    "frame_index": int(frame_idx),
                    "episode_stride": int(args.episode_stride),
                    "episode_offset": int(args.episode_offset),
                    "instruction": instruction,
                    "sampling_strategy": args.sampling_strategy,
                    "sampling_reason": frame.reason,
                    "sampling_rank": int(frame.rank),
                    "sampling_target_count": int(frame.target_count),
                    "sampling_actual_count": int(frame.actual_count),
                    "short_trajectory": bool(frame.short_trajectory),
                    **scores,
                }
                buffer.append(row)
                manifest_rows.append(
                    {
                        "dataset": "fractal20220817_data",
                        "episode_index": int(ep_idx),
                        "frame_index": int(frame_idx),
                        "instruction": instruction,
                        "sampling_strategy": args.sampling_strategy,
                        "sampling_reason": frame.reason,
                        "sampling_rank": int(frame.rank),
                    }
                )
                reason_counts[frame.reason] = reason_counts.get(frame.reason, 0) + 1
                written += 1
                if written % 10 == 0:
                    elapsed = time.time() - t0
                    print(
                        f"[label] written={written} ep={ep_idx} "
                        f"worker={args.episode_offset}/{args.episode_stride} "
                        f"fps={written/max(elapsed,1e-6):.4f}",
                        flush=True,
                    )
                if len(buffer) >= args.flush_every:
                    shard_id = len(summaries)
                    path = out / f"labels_shard_{shard_id:05d}.pkl"
                    with open(path, "wb") as f:
                        pickle.dump(buffer, f)
                    summaries.append({"path": str(path), "num_labels": len(buffer)})
                    buffer = []
                if written >= args.max_labels:
                    break
            if written >= args.max_labels:
                break
        if buffer:
            shard_id = len(summaries)
            path = out / f"labels_shard_{shard_id:05d}.pkl"
            with open(path, "wb") as f:
                pickle.dump(buffer, f)
            summaries.append({"path": str(path), "num_labels": len(buffer)})
        summary = {
            "num_labels": written,
            "num_shards": len(summaries),
            "sampling_strategy": args.sampling_strategy,
            "frames_per_episode": args.frames_per_episode,
            "uniform_frames": args.uniform_frames,
            "event_frames": args.event_frames,
            "target_frames_per_episode": args.uniform_frames + args.event_frames if args.sampling_strategy == "stageaware" else args.frames_per_episode,
            "max_episodes": args.max_episodes,
            "episodes_seen": episodes_seen,
            "episodes_used": episodes_used,
            "episode_stride": args.episode_stride,
            "episode_offset": args.episode_offset,
            "sampling_reasons": reason_counts,
            "elapsed_s": time.time() - t0,
            "shards": summaries,
        }
        with open(out / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
            for row in manifest_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("[done]", json.dumps(summary, indent=2), flush=True)
    finally:
        hook.close()


if __name__ == "__main__":
    main()
