#!/usr/bin/env python3
"""SIMPLER end-to-end latency benchmark for CogACT Gate pruning."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch


STARVLA_ROOT = Path("..")
SIMPLER_ROOT = Path("sim_cogact")
COGACT_ROOT = Path(os.environ.get("COGACT_ROOT", str(STARVLA_ROOT / "openvla-oft" / "CogACT")))

for path in (str(STARVLA_ROOT), str(COGACT_ROOT), str(SIMPLER_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from code_for_analysis.cogact_pruning.cogact_gate_pruned_policy import attach_pruned_predict  # noqa: E402
from code_for_analysis.cogact_pruning.batch_eval_simpler import build_args  # noqa: E402
from code_for_analysis.cogact_pruning.visualize_simpler_vm_v1_masks import (  # noqa: E402
    TrialSpec,
    iter_trials,
    run_rollout,
)


DEFAULT_CKPT = "checkpoints/CogACT-Base/checkpoints/CogACT-Base.pt"
DEFAULT_GATE = (
    ".._outputs/cogact_simpler/labels/"
    "fractal_google_robot_task10k_final_action_20260712_1448_task10k_gpu46_incremental/"
    "training_text_embed/h512_lr5e5_e20_v3mix_singleview_textembed/best.pt"
)


class TimedPolicy:
    def __init__(self, inner):
        self.inner = inner
        self.step_times_ms: list[float] = []

    def reset(self, *args, **kwargs):
        return self.inner.reset(*args, **kwargs)

    def step(self, *args, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.inner.step(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.step_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--gate_checkpoint", default=DEFAULT_GATE)
    p.add_argument("--tasks", nargs="+", default=["pick", "move"])
    p.add_argument("--eval_stage", choices=["visual_matching", "variant_aggregation"], default="visual_matching")
    p.add_argument("--rollouts_per_task", type=int, default=1)
    p.add_argument("--warmup_steps", type=int, default=5)
    p.add_argument("--max_episode_steps_override", type=int, default=None)
    p.add_argument("--mode", choices=["vanilla", "gate"], required=True)
    p.add_argument("--prune_rate", type=float, default=0.70)
    p.add_argument("--lambda_redundancy", type=float, default=0.04)
    p.add_argument("--cfg_scale", type=float, default=1.5)
    p.add_argument("--paper_baseline_ms", type=float, default=173.7)
    p.add_argument("--output_dir", required=True)
    return p.parse_args()


def _iter_config_trials(task: str, configs: list[tuple[str, object]], limit: int) -> list[tuple[object, TrialSpec]]:
    selected: list[tuple[object, TrialSpec]] = []
    for cfg_idx, (config_name, cfg) in enumerate(configs):
        trial_idx = 0
        for robot_init_x in cfg.robot_init_xs:
            for robot_init_y in cfg.robot_init_ys:
                for robot_init_quat in cfg.robot_init_quats:
                    if cfg.obj_variation_mode == "xy":
                        for obj_init_x in cfg.obj_init_xs:
                            for obj_init_y in cfg.obj_init_ys:
                                selected.append((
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
                                ))
                                trial_idx += 1
                                if len(selected) >= limit:
                                    return selected
                    elif cfg.obj_variation_mode == "episode":
                        start, end = cfg.obj_episode_range
                        for obj_episode_id in range(start, end):
                            selected.append((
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
                            ))
                            trial_idx += 1
                            if len(selected) >= limit:
                                return selected
                    else:
                        raise NotImplementedError(cfg.obj_variation_mode)
    return selected


def iter_va_trials(task: str, ckpt: str, limit: int) -> list[tuple[object, TrialSpec]]:
    configs: list[tuple[str, object]] = []
    if task == "pick":
        for coke_opt in ("lr_switch=True", "upright=True", "laid_vertically=True"):
            key, val = coke_opt.split("=")
            configs.append((
                f"va_pick/base/{coke_opt}",
                build_args(
                    env_name="GraspSingleOpenedCokeCanInScene-v0",
                    scene_name="google_pick_coke_can_1_v4",
                    urdf_version=None,
                    robot_init_x="0.35 0.35 1",
                    robot_init_y="0.20 0.20 1",
                    rgb_overlay_path=None,
                    max_episode_steps=80,
                    ckpt_path=ckpt,
                    obj_init_x_range="-0.35 -0.12 5",
                    obj_init_y_range="-0.02 0.42 5",
                    extra_env_kwargs={key: val.lower() == "true"},
                ),
            ))
    elif task == "move":
        configs.append((
            "va_move/base",
            build_args(
                env_name="MoveNearGoogleInScene-v0",
                scene_name="google_pick_coke_can_1_v4",
                urdf_version=None,
                robot_init_x="0.35 0.35 1",
                robot_init_y="0.21 0.21 1",
                rgb_overlay_path=None,
                max_episode_steps=80,
                ckpt_path=ckpt,
                obj_variation_mode="episode",
                obj_init_x_range="episode",
                obj_init_y_range="episode",
                robot_init_rot_rpy_range="0 0 1 0 0 1 -0.09 -0.09 1",
            ),
        ))
    elif task == "drawer":
        for env_name in (
            "OpenTopDrawerCustomInScene-v0",
            "OpenMiddleDrawerCustomInScene-v0",
            "OpenBottomDrawerCustomInScene-v0",
            "CloseTopDrawerCustomInScene-v0",
            "CloseMiddleDrawerCustomInScene-v0",
            "CloseBottomDrawerCustomInScene-v0",
        ):
            configs.append((
                f"va_drawer/base/{env_name}",
                build_args(
                    env_name=env_name,
                    scene_name="frl_apartment_stage_simple",
                    urdf_version=None,
                    robot_init_x="0.65 0.85 3",
                    robot_init_y="-0.2 0.2 3",
                    rgb_overlay_path=None,
                    max_episode_steps=113,
                    ckpt_path=ckpt,
                    enable_raytracing=True,
                    obj_init_x_range="0 0 1",
                    obj_init_y_range="0 0 1",
                ),
            ))
    elif task == "apple":
        configs.append((
            "va_apple/base",
            build_args(
                env_name="PlaceIntoClosedTopDrawerCustomInScene-v0",
                scene_name="frl_apartment_stage_simple",
                urdf_version=None,
                robot_init_x="0.65 0.65 1",
                robot_init_y="-0.2 0.2 3",
                rgb_overlay_path=None,
                max_episode_steps=200,
                ckpt_path=ckpt,
                enable_raytracing=True,
                obj_init_x_range="-0.08 -0.02 3",
                obj_init_y_range="-0.02 0.08 3",
                extra_env_kwargs={"model_ids": "apple"},
            ),
        ))
    else:
        raise KeyError(task)
    return _iter_config_trials(task, configs, limit)


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "min_ms": None, "p10_ms": None, "p25_ms": None, "mean_ms": None, "median_ms": None, "p90_ms": None, "std_ms": None}
    vals = sorted(float(v) for v in values)
    def pct(q: float) -> float:
        idx = min(len(vals) - 1, max(0, int(np.ceil(q * len(vals))) - 1))
        return float(vals[idx])
    p90_idx = min(len(vals) - 1, int(np.ceil(0.9 * len(vals))) - 1)
    return {
        "n": len(vals),
        "min_ms": float(vals[0]),
        "p10_ms": pct(0.10),
        "p25_ms": pct(0.25),
        "mean_ms": float(statistics.mean(vals)),
        "median_ms": float(statistics.median(vals)),
        "p90_ms": float(vals[p90_idx]),
        "std_ms": float(statistics.pstdev(vals)) if len(vals) > 1 else 0.0,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    os.chdir(SIMPLER_ROOT)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    print(f"[load] CogACT checkpoint: {args.ckpt}", flush=True)
    from simpler_env.policies.sim_cogact import CogACTInference

    policy = CogACTInference(
        saved_model_path=args.ckpt,
        policy_setup="google_robot",
        action_scale=1.0,
        action_model_type="DiT-B",
        cfg_scale=float(args.cfg_scale),
        use_bf16=True,
    )
    if args.mode == "gate":
        print(f"[load] Gate checkpoint: {args.gate_checkpoint}", flush=True)
        attach_pruned_predict(
            policy,
            args.gate_checkpoint,
            prune_rate=float(args.prune_rate),
            lambda_redundancy=float(args.lambda_redundancy),
        )

    timed = TimedPolicy(policy)
    all_times: list[float] = []
    step_rows: list[dict] = []
    rows: list[dict] = []
    for task in args.tasks:
        if args.eval_stage == "variant_aggregation":
            trials = iter_va_trials(task, args.ckpt, int(args.rollouts_per_task))
        else:
            trials = iter_trials(task, args.ckpt, int(args.rollouts_per_task))
        for local_idx, (cfg, trial) in enumerate(trials):
            timed.step_times_ms = []
            rid = f"{task}_cfg{trial.config_index:03d}_trial{trial.trial_index:03d}_local{local_idx:02d}"
            print(f"[rollout] {args.mode} {rid} config={trial.config_name}", flush=True)
            t0 = time.perf_counter()
            result = run_rollout(
                timed,
                cfg,
                trial,
                verbose_steps=False,
                max_episode_steps_override=args.max_episode_steps_override,
            )
            elapsed = time.perf_counter() - t0
            used = timed.step_times_ms[int(args.warmup_steps):]
            all_times.extend(used)
            for step_i, latency in enumerate(timed.step_times_ms):
                step_rows.append({
                    "mode": args.mode,
                    "eval_stage": args.eval_stage,
                    "task": task,
                    "rollout_id": rid,
                    "step": step_i,
                    "used_after_warmup": step_i >= int(args.warmup_steps),
                    "latency_ms": float(latency),
                })
            row = {
                "mode": args.mode,
                "eval_stage": args.eval_stage,
                "task": task,
                "rollout_id": rid,
                "success": bool(result["success"]),
                "truncated": bool(result["truncated"]),
                "steps": int(result["steps"]),
                "elapsed_s": float(elapsed),
                **summarize(used),
            }
            rows.append(row)
            print(
                f"[rollout] done {rid} success={row['success']} steps={row['steps']} "
                f"mean={row['mean_ms']:.2f}ms",
                flush=True,
            )

    summary = {
        "mode": args.mode,
        "eval_stage": args.eval_stage,
        "prune_rate": float(args.prune_rate) if args.mode == "gate" else 0.0,
        "lambda_redundancy": float(args.lambda_redundancy),
        "policy_latency_ms": summarize(all_times),
        "rollouts": rows,
    }
    if args.mode == "gate" and hasattr(policy, "_starvla_gate_prune_stats"):
        s = policy._starvla_gate_prune_stats
        summary["gate_breakdown_ms"] = {
            "gate_projector_score_mean": summarize(s.gate_ms),
            "pruned_vlm_mean": summarize(s.pruned_vlm_ms),
            "action_head_mean": summarize(s.action_head_ms),
            "sum_cuda_events_mean": summarize(s.total_predict_ms),
            "keep_tokens_mean": float(np.mean(s.keep_tokens)) if s.keep_tokens else None,
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(out / "rollouts.csv", rows)
    write_csv(out / "step_times.csv", step_rows)
    print(f"[done] {out}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
