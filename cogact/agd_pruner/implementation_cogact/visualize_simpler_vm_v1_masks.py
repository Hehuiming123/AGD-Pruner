#!/usr/bin/env python3
"""CogACT SIMPLER Visual Matching V1 mask visualizations.

Runs a small set of online SIMPLER Visual Matching rollouts, samples four
keyframes per rollout, computes final-action V1 gradients on the projected
single-view visual tokens, and renders original/masked image pairs.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image, ImageDraw


STARVLA_ROOT = Path("..")
SIMPLER_ROOT = Path("sim_cogact")
COGACT_ROOT = STARVLA_ROOT / "openvla-oft" / "CogACT"

for path in (str(STARVLA_ROOT), str(COGACT_ROOT), str(SIMPLER_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from code_for_analysis.cogact_pruning.batch_eval_simpler import (  # noqa: E402
    get_apple_configs,
    get_drawer_configs,
    get_move_configs,
    get_pick_configs,
)
from code_for_analysis.cogact_pruning.cogact_full_action_utils import (  # noqa: E402
    ProjectorHook,
    ddim_final_action,
    encode_cognition,
    stable_int_hash,
)


TASK_BUILDERS = {
    "pick": get_pick_configs,
    "move": get_move_configs,
    "drawer": get_drawer_configs,
    "apple": get_apple_configs,
}


@dataclass
class TrialSpec:
    task: str
    config_name: str
    config_index: int
    trial_index: int
    robot_init_x: float
    robot_init_y: float
    robot_init_quat: np.ndarray
    obj_init_x: float | None = None
    obj_init_y: float | None = None
    obj_episode_id: int | None = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/CogACT-Base/checkpoints/CogACT-Base.pt")
    p.add_argument("--tasks", nargs="+", default=["pick", "move", "drawer", "apple"],
                   choices=sorted(TASK_BUILDERS))
    p.add_argument("--rollouts_per_task", type=int, default=2)
    p.add_argument("--prune_rates", default="0.70,0.90")
    p.add_argument("--output_dir", default="../outputs/cogact_simpler/vm_v1_mask_visualizations")
    p.add_argument("--panel_size", type=int, default=256)
    p.add_argument("--mask_alpha", type=float, default=0.82)
    p.add_argument("--separator_width", type=int, default=3)
    p.add_argument("--ddim_steps", type=int, default=10)
    p.add_argument("--cfg_scale", type=float, default=1.5)
    p.add_argument("--base_seed", type=int, default=20260711)
    p.add_argument("--max_episode_steps_override", type=int, default=None,
                   help="Optional debug cap. Default uses the official task config.")
    p.add_argument("--verbose_steps", action="store_true")
    return p.parse_args()


def safe_filename(text: str, max_len: int = 150) -> str:
    text = text.strip().lower()
    text = re.sub(r"[\\/:,;\"'`!?()\[\]{}<>|]+", "", text)
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")[:max_len] or "instruction"


def grid_shape(n: int) -> tuple[int, int]:
    h = int(round(np.sqrt(n)))
    w = int(np.ceil(n / max(1, h)))
    return h, w


def token_boxes(width: int, height: int, n: int):
    gh, gw = grid_shape(n)
    for idx in range(n):
        r, c = divmod(idx, gw)
        x0 = int(round(c * width / gw))
        x1 = int(round((c + 1) * width / gw))
        y0 = int(round(r * height / gh))
        y1 = int(round((r + 1) * height / gh))
        yield idx, x0, y0, x1, y1


def pruning_mask(img: Image.Image, keep: np.ndarray, alpha: float) -> Image.Image:
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    dark = (25, 25, 25, int(255 * alpha))
    for idx, x0, y0, x1, y1 in token_boxes(base.width, base.height, int(keep.size)):
        if not bool(keep[idx]):
            draw.rectangle((x0, y0, max(x0, x1), max(y0, y1)), fill=dark)
    return Image.alpha_composite(base, overlay).convert("RGB")


def resize_panel(image: np.ndarray | Image.Image, size: int) -> Image.Image:
    img = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image, dtype=np.uint8))
    img = img.convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.BICUBIC)
    return img


def render_pair(image: np.ndarray | Image.Image, keep: np.ndarray, *, panel: int, sep: int, alpha: float) -> Image.Image:
    original = resize_panel(image, panel)
    masked = pruning_mask(original, keep, alpha)
    width = panel * 2 + sep
    sheet = Image.new("RGB", (width, panel), (255, 255, 255))
    sheet.paste(original, (0, 0))
    sheet.paste(masked, (panel + sep, 0))
    draw = ImageDraw.Draw(sheet)
    sx = panel + sep // 2
    draw.line((sx, 0, sx, panel), fill=(139, 0, 0), width=sep)
    return sheet


def topk_keep(scores: np.ndarray, prune_rate: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    keep_count = int(np.floor((1.0 - float(prune_rate)) * scores.size))
    keep_count = max(1, min(scores.size, keep_count))
    order = np.argsort(-np.nan_to_num(scores, nan=-np.inf, posinf=np.inf, neginf=-np.inf), kind="stable")
    keep = np.zeros(scores.size, dtype=bool)
    keep[order[:keep_count]] = True
    return keep


def pick_keyframes(num_frames: int) -> list[int]:
    if num_frames <= 0:
        return []
    candidates = [int(num_frames * r) for r in (0.08, 0.33, 0.62, 0.88)]
    candidates = [max(0, min(num_frames - 1, i)) for i in candidates]
    out: list[int] = []
    for i in candidates:
        if i not in out:
            out.append(i)
    fallback = [int(num_frames * r) for r in (0.18, 0.45, 0.72, 0.95)]
    for i in fallback:
        i = max(0, min(num_frames - 1, i))
        if i not in out:
            out.append(i)
        if len(out) >= 4:
            break
    while len(out) < 4:
        out.append(out[-1] if out else 0)
    return sorted(out[:4])


def iter_trials(task: str, ckpt: str, limit: int) -> list[tuple[object, TrialSpec]]:
    builder = TASK_BUILDERS[task]
    configs = builder(ckpt) if task != "apple" else builder(ckpt, mode="official_vm")
    selected: list[tuple[object, TrialSpec]] = []
    for cfg_idx, (config_name, cfg) in enumerate(configs):
        trial_idx = 0
        for robot_init_x in cfg.robot_init_xs:
            for robot_init_y in cfg.robot_init_ys:
                for robot_init_quat in cfg.robot_init_quats:
                    if cfg.obj_variation_mode == "xy":
                        for obj_init_x in cfg.obj_init_xs:
                            for obj_init_y in cfg.obj_init_ys:
                                selected.append(
                                    (
                                        cfg,
                                        TrialSpec(
                                            task=task,
                                            config_name=config_name,
                                            config_index=cfg_idx,
                                            trial_index=trial_idx,
                                            robot_init_x=float(robot_init_x),
                                            robot_init_y=float(robot_init_y),
                                            robot_init_quat=np.asarray(robot_init_quat),
                                            obj_init_x=float(obj_init_x),
                                            obj_init_y=float(obj_init_y),
                                        ),
                                    )
                                )
                                trial_idx += 1
                                if len(selected) >= limit:
                                    return selected
                    elif cfg.obj_variation_mode == "episode":
                        start, end = cfg.obj_episode_range
                        for obj_episode_id in range(start, end):
                            selected.append(
                                (
                                    cfg,
                                    TrialSpec(
                                        task=task,
                                        config_name=config_name,
                                        config_index=cfg_idx,
                                        trial_index=trial_idx,
                                        robot_init_x=float(robot_init_x),
                                        robot_init_y=float(robot_init_y),
                                        robot_init_quat=np.asarray(robot_init_quat),
                                        obj_episode_id=int(obj_episode_id),
                                    ),
                                )
                            )
                            trial_idx += 1
                            if len(selected) >= limit:
                                return selected
                    else:
                        raise NotImplementedError(cfg.obj_variation_mode)
    return selected


def run_rollout(model, cfg, trial: TrialSpec, *, verbose_steps: bool, max_episode_steps_override: int | None):
    from simpler_env.evaluation.maniskill2_evaluator import _run_episode_with_infra_retries  # noqa: F401
    from simpler_env.utils.env.env_builder import build_maniskill2_env, get_robot_control_mode
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

    control_mode = get_robot_control_mode(cfg.robot, cfg.policy_model)
    kwargs = dict(
        obs_mode="rgbd",
        robot=cfg.robot,
        sim_freq=cfg.sim_freq,
        control_mode=control_mode,
        control_freq=cfg.control_freq,
        max_episode_steps=int(max_episode_steps_override or cfg.max_episode_steps),
        scene_name=cfg.scene_name,
        camera_cfgs={"add_segmentation": True},
        rgb_overlay_path=cfg.rgb_overlay_path,
    )
    additional = dict(cfg.additional_env_build_kwargs)
    if cfg.enable_raytracing:
        ray = {"shader_dir": "rt"}
        ray.update(additional)
        additional = ray

    env = None
    try:
        env = build_maniskill2_env(cfg.env_name, **additional, **kwargs)
        reset_options = {
            "robot_init_options": {
                "init_xy": np.array([trial.robot_init_x, trial.robot_init_y]),
                "init_rot_quat": trial.robot_init_quat,
            }
        }
        if trial.obj_init_x is not None:
            reset_options["obj_init_options"] = {"init_xy": np.array([trial.obj_init_x, trial.obj_init_y])}
        else:
            reset_options["obj_init_options"] = {"episode_id": int(trial.obj_episode_id)}
        obs, _ = env.reset(options=reset_options)
        is_final_subtask = env.is_final_subtask()
        task_description = env.get_language_instruction()
        image = get_image_from_maniskill2_obs_dict(env, obs, camera_name=cfg.obs_camera_name)
        images = [image]
        frame_instructions = [task_description]
        predicted_actions = []
        infos = []
        model.reset(task_description)

        predicted_terminated = False
        done = False
        truncated = False
        timestep = 0
        final_info = {}
        while not (predicted_terminated or truncated):
            raw_action, action = model.step(image, task_description)
            predicted_actions.append(raw_action)
            predicted_terminated = bool(action["terminate_episode"][0] > 0)
            if predicted_terminated and not is_final_subtask:
                predicted_terminated = False
                env.advance_to_next_subtask()

            obs, reward, done, truncated, info = env.step(
                np.concatenate([action["world_vector"], action["rot_axangle"], action["gripper"]])
            )
            final_info = info
            infos.append(info)
            new_task_description = env.get_language_instruction()
            if new_task_description != task_description:
                task_description = new_task_description
            is_final_subtask = env.is_final_subtask()
            if verbose_steps:
                print(f"[step] {trial.task} rollout={trial.trial_index} t={timestep} done={done} info={info}", flush=True)
            image = get_image_from_maniskill2_obs_dict(env, obs, camera_name=cfg.obs_camera_name)
            images.append(image)
            frame_instructions.append(task_description)
            timestep += 1

        return {
            "instruction": task_description,
            "frame_instructions": frame_instructions,
            "images": images,
            "success": bool(done),
            "truncated": bool(truncated),
            "steps": timestep,
            "final_info": final_info,
            "predicted_actions": predicted_actions,
            "infos": infos,
        }
    finally:
        if env is not None:
            with contextlib.suppress(Exception):
                env.close()
        gc.collect()


def v1_final_action_scores(vla, hook: ProjectorHook, image: np.ndarray, instruction: str, *,
                           ddim_steps: int, cfg_scale: float, seed: int) -> np.ndarray:
    vla.zero_grad(set_to_none=True)
    hook.keep_mask = None
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    cognition = encode_cognition(vla, hook, pil, instruction)
    projected = hook.tensor
    if projected is None:
        raise RuntimeError("projector hook did not capture visual tokens")
    model_dtype = next(vla.action_model.net.parameters()).dtype
    generator = torch.Generator(device=cognition.device)
    generator.manual_seed(int(seed))
    noise = torch.randn(
        cognition.shape[0],
        vla.future_action_window_size + 1,
        vla.action_model.in_channels,
        device=cognition.device,
        dtype=model_dtype,
        generator=generator,
    )
    action = ddim_final_action(vla, cognition, noise, ddim_steps=ddim_steps, cfg_scale=cfg_scale)
    loss = action.square().mean()
    grad = torch.autograd.grad(loss, projected, retain_graph=False)[0]
    scores = grad.detach().float().square().sum(dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
    if scores.size != 256:
        raise RuntimeError(f"Expected CogACT SIMPLER single-view 256 visual tokens, got {scores.size}")
    del cognition, projected, noise, action, loss, grad
    torch.cuda.empty_cache()
    return scores


def write_metadata(path: Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    os.chdir(SIMPLER_ROOT)
    out_dir = Path(args.output_dir)
    images_dir = out_dir / "images"
    rollouts_dir = out_dir / "rollout_frames"
    images_dir.mkdir(parents=True, exist_ok=True)
    rollouts_dir.mkdir(parents=True, exist_ok=True)
    prune_rates = [float(x) for x in args.prune_rates.split(",") if x.strip()]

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

    metadata = []
    rollout_summary = []
    try:
        for task in args.tasks:
            trials = iter_trials(task, args.ckpt, args.rollouts_per_task)
            if len(trials) < args.rollouts_per_task:
                print(f"[warn] task={task} only found {len(trials)} trials", flush=True)
            for local_idx, (cfg, trial) in enumerate(trials):
                print(f"[rollout] task={task} local={local_idx} config={trial.config_name} trial={trial.trial_index}", flush=True)
                t0 = time.time()
                rollout = run_rollout(
                    model,
                    cfg,
                    trial,
                    verbose_steps=args.verbose_steps,
                    max_episode_steps_override=args.max_episode_steps_override,
                )
                elapsed = time.time() - t0
                instruction = str(rollout["instruction"])
                frames = rollout["images"]
                frame_instructions = rollout["frame_instructions"]
                keyframes = pick_keyframes(len(frames))
                instr_name = safe_filename(instruction)
                rollout_id = f"{task}_cfg{trial.config_index:03d}_trial{trial.trial_index:03d}_local{local_idx:02d}"
                rollout_summary.append(
                    {
                        "task": task,
                        "rollout_id": rollout_id,
                        "instruction": instruction,
                        "success": bool(rollout["success"]),
                        "truncated": bool(rollout["truncated"]),
                        "num_frames": len(frames),
                        "steps": int(rollout["steps"]),
                        "elapsed_s": round(elapsed, 3),
                        "config_name": trial.config_name,
                    }
                )
                print(
                    f"[rollout] done task={task} success={rollout['success']} frames={len(frames)} "
                    f"keyframes={keyframes} elapsed={elapsed:.1f}s",
                    flush=True,
                )

                raw_frame_dir = rollouts_dir / rollout_id
                raw_frame_dir.mkdir(parents=True, exist_ok=True)
                for frame_idx in keyframes:
                    frame_instruction = str(frame_instructions[min(frame_idx, len(frame_instructions) - 1)])
                    frame_instr_name = safe_filename(frame_instruction)
                    Image.fromarray(np.asarray(frames[frame_idx], dtype=np.uint8)).save(
                        raw_frame_dir / f"{frame_instr_name}__frame{frame_idx:04d}__original.png"
                    )

                for frame_idx in keyframes:
                    frame_instruction = str(frame_instructions[min(frame_idx, len(frame_instructions) - 1)])
                    frame_instr_name = safe_filename(frame_instruction)
                    seed = args.base_seed + stable_int_hash(f"{rollout_id}:{frame_idx}:{frame_instruction}", modulo=10_000_000)
                    t_grad = time.time()
                    scores = v1_final_action_scores(
                        model.vla,
                        hook,
                        frames[frame_idx],
                        frame_instruction,
                        ddim_steps=int(args.ddim_steps),
                        cfg_scale=float(args.cfg_scale),
                        seed=int(seed),
                    )
                    grad_elapsed = time.time() - t_grad
                    for prune_rate in prune_rates:
                        keep = topk_keep(scores, prune_rate)
                        prune_pct = int(round(prune_rate * 100))
                        fig = render_pair(
                            frames[frame_idx],
                            keep,
                            panel=int(args.panel_size),
                            sep=int(args.separator_width),
                            alpha=float(args.mask_alpha),
                        )
                        filename = (
                            f"{frame_instr_name}__{rollout_id}__frame{frame_idx:04d}"
                            f"__prune{prune_pct:02d}.png"
                        )
                        save_path = images_dir / filename
                        fig.save(save_path, dpi=(300, 300))
                        metadata.append(
                            {
                                "task": task,
                                "rollout_id": rollout_id,
                                "instruction": frame_instruction,
                                "frame_index": int(frame_idx),
                                "prune_rate": float(prune_rate),
                                "keep_tokens": int(keep.sum()),
                                "num_tokens": int(keep.size),
                                "success": bool(rollout["success"]),
                                "gradient_elapsed_s": round(grad_elapsed, 3),
                                "path": str(save_path),
                            }
                        )
                    print(
                        f"[grad] {rollout_id} frame={frame_idx} tokens=256 "
                        f"elapsed={grad_elapsed:.2f}s saved={len(prune_rates)}",
                        flush=True,
                    )
                write_metadata(out_dir / "metadata.csv", metadata)
                with (out_dir / "rollouts.json").open("w", encoding="utf-8") as f:
                    json.dump(rollout_summary, f, indent=2)
    finally:
        hook.close()

    write_metadata(out_dir / "metadata.csv", metadata)
    with (out_dir / "rollouts.json").open("w", encoding="utf-8") as f:
        json.dump(rollout_summary, f, indent=2)
    print(f"[done] images={len(metadata)} dir={images_dir}", flush=True)


if __name__ == "__main__":
    main()
