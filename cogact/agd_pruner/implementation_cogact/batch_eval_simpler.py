#!/usr/bin/env python3
"""Batch SIMPLER Visual Matching evaluation for CogACT.
Loads model ONCE, runs all configs sequentially, reports per-config success.
Fixes the official script's per-config model reload problem."""

import argparse
import contextlib
import json
import os
import sys
import time
import numpy as np

# Suppress TF/JAX warnings
os.environ["DISPLAY"] = ""
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def build_args(env_name, scene_name, urdf_version, robot_init_x, robot_init_y,
               rgb_overlay_path, max_episode_steps=113, enable_raytracing=False,
               obj_variation_mode="xy", obj_init_x_range="0 0 1", obj_init_y_range="0 0 1",
               robot_init_rot_quat_center="0 0 0 1", robot_init_rot_rpy_range="0 0 1 0 0 1 0 0 1",
               ckpt_path=None, tf_memory_limit=3072, extra_env_kwargs=None):
    """Build an argparse.Namespace for a single config."""
    ns = argparse.Namespace()
    ns.policy_model = "cogact"
    ns.policy_setup = "google_robot"
    ns.ckpt_path = ckpt_path
    ns.env_name = env_name
    ns.scene_name = scene_name
    ns.robot = "google_robot_static"
    ns.control_freq = 3
    ns.sim_freq = 513
    ns.max_episode_steps = max_episode_steps
    ns.enable_raytracing = enable_raytracing
    ns.obj_variation_mode = obj_variation_mode
    ns.additional_env_save_tags = None
    ns.obs_camera_name = None
    ns.action_scale = 1.0
    ns.tf_memory_limit = tf_memory_limit
    ns.octo_init_rng = 0
    ns.logging_dir = "./results"
    ns.additional_env_build_kwargs = {}
    if urdf_version is not None:
        ns.additional_env_build_kwargs["urdf_version"] = urdf_version
    if extra_env_kwargs:
        ns.additional_env_build_kwargs.update(extra_env_kwargs)
    # Parse ranges
    def _parse(s):
        parts = [float(x) for x in s.split()]
        return np.linspace(parts[0], parts[1], int(parts[2])) if len(parts) == 3 else np.array([float(x) for x in parts])

    ns.robot_init_xs = _parse(robot_init_x)
    ns.robot_init_ys = _parse(robot_init_y)
    from sapien.core import Pose
    from transforms3d.euler import euler2quat

    quat_center = np.array([float(x) for x in robot_init_rot_quat_center.split()], dtype=np.float32)
    rpy_parts = [float(x) for x in robot_init_rot_rpy_range.split()]
    rs = np.linspace(rpy_parts[0], rpy_parts[1], int(rpy_parts[2]))
    ps = np.linspace(rpy_parts[3], rpy_parts[4], int(rpy_parts[5]))
    ys = np.linspace(rpy_parts[6], rpy_parts[7], int(rpy_parts[8]))
    ns.robot_init_quats = []
    for r in rs:
        for p in ps:
            for y in ys:
                ns.robot_init_quats.append((Pose(q=euler2quat(r, p, y)) * Pose(q=quat_center)).q)
    ns.obj_init_xs = _parse(obj_init_x_range) if obj_init_x_range != "episode" else np.array([])
    ns.obj_init_ys = _parse(obj_init_y_range) if obj_init_y_range != "episode" else np.array([])
    ns.obj_episode_range = (0, 60)

    ns.rgb_overlay_path = rgb_overlay_path if rgb_overlay_path and rgb_overlay_path != "none" else None
    return ns


def get_drawer_configs(ckpt_path):
    """Generate all drawer Visual Matching configs."""
    configs = []
    envs = [
        "OpenTopDrawerCustomInScene-v0", "OpenMiddleDrawerCustomInScene-v0",
        "OpenBottomDrawerCustomInScene-v0", "CloseTopDrawerCustomInScene-v0",
        "CloseMiddleDrawerCustomInScene-v0", "CloseBottomDrawerCustomInScene-v0",
    ]
    urdfs = ["recolor_cabinet_visual_matching_1", "recolor_tabletop_visual_matching_1",
             "recolor_tabletop_visual_matching_2", None]
    overlays = {
        "a0": ("0.644 0.644 1", "-0.179 -0.179 1", "open_drawer_a0.png"),
        "a1": ("0.765 0.765 1", "-0.182 -0.182 1", "open_drawer_a1.png"),
        "a2": ("0.889 0.889 1", "-0.203 -0.203 1", "open_drawer_a2.png"),
        "b0": ("0.652 0.652 1", "0.009 0.009 1", "open_drawer_b0.png"),
        "b1": ("0.752 0.752 1", "0.009 0.009 1", "open_drawer_b1.png"),
        "b2": ("0.851 0.851 1", "0.035 0.035 1", "open_drawer_b2.png"),
        "c0": ("0.665 0.665 1", "0.224 0.224 1", "open_drawer_c0.png"),
        "c1": ("0.765 0.765 1", "0.222 0.222 1", "open_drawer_c1.png"),
        "c2": ("0.865 0.865 1", "0.222 0.222 1", "open_drawer_c2.png"),
    }
    drawer_extra = {"station_name": "mk_station_recolor", "light_mode": "simple", "disable_bad_material": True}
    for env_name in envs:
        for urdf in urdfs:
            for ov_name, (rx, ry, rgb) in overlays.items():
                cfg = build_args(
                    env_name=env_name, scene_name="dummy_drawer", urdf_version=urdf,
                    robot_init_x=rx, robot_init_y=ry, rgb_overlay_path=f"./ManiSkill2_real2sim/data/real_inpainting/{rgb}",
                    ckpt_path=ckpt_path, extra_env_kwargs=drawer_extra,
                )
                configs.append((f"drawer/{env_name}/urdf={urdf}/ov={ov_name}", cfg))
    return configs


def get_apple_configs(ckpt_path, mode="official_vm", allow_extended=False):
    """Generate apple (put in drawer) Visual Matching configs.

    official_vm (default): 4 URDF × 3 overlays × 9 xy = 108 trials
    extended_episode_sweep: 4 URDF × 6 overlays × 60 episodes = 1440 trials
    """
    if mode == "extended_episode_sweep":
        if not allow_extended:
            raise ValueError(
                "Refusing to run apple extended_episode_sweep by default. "
                "The official Google Robot Visual Matching apple protocol is "
                "4 URDF x 3 overlays x 9 xy = 108 trials. Pass "
                "--allow_extended_apple only for non-comparable debugging."
            )
        return _get_apple_configs_extended(ckpt_path)

    # ── Official VM: 108 trials = 4 URDF × 3 overlays × 9 xy ────────
    configs = []
    urdfs = ["recolor_cabinet_visual_matching_1", "recolor_tabletop_visual_matching_1",
             "recolor_tabletop_visual_matching_2", None]
    # 3 overlay positions with specific robot init, rotation, and rgb overlay
    overlays = {
        "a0": ("0.644 0.644 1", "-0.179 -0.179 1", "0 0 1 0 0 1 -0.03 -0.03 1",
               "./ManiSkill2_real2sim/data/real_inpainting/open_drawer_a0.png"),
        "b0": ("0.652 0.652 1", "0.009 0.009 1", "0 0 1 0 0 1 0 0 1",
               "./ManiSkill2_real2sim/data/real_inpainting/open_drawer_b0.png"),
        "c0": ("0.665 0.665 1", "0.224 0.224 1", "0 0 1 0 0 1 0 0 1",
               "./ManiSkill2_real2sim/data/real_inpainting/open_drawer_c0.png"),
    }
    apple_extra = {"station_name": "mk_station_recolor", "light_mode": "simple",
                   "disable_bad_material": True, "model_ids": "baked_apple_v2"}
    for urdf in urdfs:
        apple_extra["urdf_version"] = urdf
        for ov_name, (rx, ry, rpy, rgb) in overlays.items():
            cfg = build_args(
                env_name="PlaceIntoClosedTopDrawerCustomInScene-v0", scene_name="dummy_drawer",
                urdf_version=urdf, robot_init_x=rx, robot_init_y=ry,
                robot_init_rot_rpy_range=rpy,
                rgb_overlay_path=rgb, max_episode_steps=200, ckpt_path=ckpt_path,
                enable_raytracing=True,
                obj_variation_mode="xy",
                obj_init_x_range="-0.08 -0.02 3", obj_init_y_range="-0.02 0.08 3",
                extra_env_kwargs=dict(apple_extra),
            )
            configs.append((f"apple/urdf={urdf}/ov={ov_name}", cfg))

    total_trials = len(configs) * 9  # 9 xy positions per config
    assert total_trials == 108, f"Apple official VM should have 108 trials, got {total_trials} ({len(configs)} configs × 9 xy)"
    print(f"[SIMPLER-VM][apple] Official VM: {total_trials} trials = {len(urdfs)} URDF × {len(overlays)} overlays × 9 xy", flush=True)
    return configs


def trial_count(cfg) -> int:
    """Number of environment episodes generated by one SIMPLER config."""
    robot_count = int(
        len(getattr(cfg, "robot_init_xs", np.array([0])))
        * len(getattr(cfg, "robot_init_ys", np.array([0])))
        * len(getattr(cfg, "robot_init_quats", [0]))
    )
    mode = getattr(cfg, "obj_variation_mode", "xy")
    if mode == "episode":
        start, end = getattr(cfg, "obj_episode_range", (0, 0))
        return robot_count * int(end - start)
    xs = getattr(cfg, "obj_init_xs", np.array([0]))
    ys = getattr(cfg, "obj_init_ys", np.array([0]))
    return robot_count * int(len(xs) * len(ys))


def task_name(config_name: str) -> str:
    return config_name.split("/", 1)[0]


def summarize_configs(configs):
    summary = {}
    for name, cfg in configs:
        task = task_name(name)
        item = summary.setdefault(task, {"configs": 0, "trials": 0})
        item["configs"] += 1
        item["trials"] += trial_count(cfg)
    return summary


def validate_official_vm(configs, tasks):
    """Fail early if a task silently expands to a non-official VM scale."""
    expected = {
        "pick": 300,
        "drawer": 216,
        "apple": 108,
        # This batch evaluator intentionally keeps the existing 4 x 25-xy
        # move-near protocol used in our previous CogACT VM runs. The upstream
        # shell script also contains a 4 x 60 episode variant; keep this check
        # local to the batch evaluator's protocol to avoid mixing definitions.
        "move": 100,
    }
    summary = summarize_configs(configs)
    for task in tasks:
        if task not in expected:
            continue
        got = int(summary.get(task, {}).get("trials", 0))
        if got != expected[task]:
            raise RuntimeError(
                f"Task {task} has {got} trials, expected {expected[task]} for this "
                "Google Robot Visual Matching batch protocol. Refusing to run."
            )
    return summary


def _get_apple_configs_extended(ckpt_path):
    """Extended episode sweep: 4 URDF × 6 overlays × 60 episodes = 1440 trials (NOT the official VM baseline)."""
    configs = []
    urdfs = ["recolor_cabinet_visual_matching_1", "recolor_tabletop_visual_matching_1",
             "recolor_tabletop_visual_matching_2", None]
    overlays = {
        "a0": ("0.35 0.35 1", "0.21 0.21 1"),
        "a1": ("0.75 0.75 1", "0.21 0.21 1"),
        "b0": ("0.65 0.65 1", "0.01 0.01 1"),
        "b1": ("0.85 0.85 1", "0.01 0.01 1"),
        "c0": ("0.35 0.35 1", "-0.17 -0.17 1"),
        "c1": ("0.75 0.75 1", "-0.17 -0.17 1"),
    }
    print("[SIMPLER-VM][apple] Extended episode sweep enabled: this is NOT the official 108-trial VM baseline.", flush=True)
    for urdf in urdfs:
        for ov_name, (rx, ry) in overlays.items():
            cfg = build_args(
                env_name="PlaceIntoClosedTopDrawerCustomInScene-v0", scene_name="dummy_drawer",
                urdf_version=urdf, robot_init_x=rx, robot_init_y=ry,
                rgb_overlay_path="none", max_episode_steps=150, ckpt_path=ckpt_path,
                obj_variation_mode="episode", obj_init_x_range="episode", obj_init_y_range="episode",
            )
            configs.append((f"apple_ext/urdf={urdf}/ov={ov_name}", cfg))
    print(f"[SIMPLER-VM][apple] Extended sweep: {len(configs)} configs × 60 episodes = 1440 trials", flush=True)
    return configs


def get_pick_configs(ckpt_path):
    """Generate all pick coke can Visual Matching configs.
    Official: 4 URDF × 3 coke_can_options × 25 xy = 300 trials."""
    configs = []
    urdfs = [None, "recolor_tabletop_visual_matching_1",
             "recolor_tabletop_visual_matching_2", "recolor_cabinet_visual_matching_1"]
    coke_can_options = ["lr_switch=True", "upright=True", "laid_vertically=True"]
    for urdf in urdfs:
        for coke_opt in coke_can_options:
            coke_key, coke_val = coke_opt.split("=")
            cfg = build_args(
                env_name="GraspSingleOpenedCokeCanInScene-v0", scene_name="google_pick_coke_can_1_v4",
                urdf_version=urdf, robot_init_x="0.35 0.35 1", robot_init_y="0.20 0.20 1",
                rgb_overlay_path="./ManiSkill2_real2sim/data/real_inpainting/google_coke_can_real_eval_1.png",
                max_episode_steps=80,
                ckpt_path=ckpt_path, extra_env_kwargs={coke_key: coke_val.lower() == "true"},
                obj_init_x_range="-0.35 -0.12 5", obj_init_y_range="-0.02 0.42 5",
            )
            configs.append((f"pick/urdf={urdf}/{coke_opt}", cfg))
    print(f"[SIMPLER-VM][pick] {len(configs)} configs = {len(urdfs)} URDF × {len(coke_can_options)} coke_options", flush=True)
    return configs


def get_move_configs(ckpt_path):
    """Generate all move near Visual Matching configs."""
    configs = []
    urdfs = ["recolor_cabinet_visual_matching_1", "recolor_tabletop_visual_matching_1",
             "recolor_tabletop_visual_matching_2", None]
    for urdf in urdfs:
        cfg = build_args(
            env_name="MoveNearGoogleBakedTexInScene-v0", scene_name="google_pick_coke_can_1_v4",
            urdf_version=urdf, robot_init_x="0.35 0.35 1", robot_init_y="0.2 0.2 1",
            rgb_overlay_path="./ManiSkill2_real2sim/data/real_inpainting/google_coke_can_real_eval_1.png",
            ckpt_path=ckpt_path,
            obj_init_x_range="-0.35 -0.12 5", obj_init_y_range="-0.02 0.42 5",
        )
        configs.append((f"move/urdf={urdf}", cfg))
    return configs


def get_pick_va_configs(ckpt_path):
    """Generate CogACT Google Robot Pick-Coke Variant Aggregation configs.

    Mirrors sim_cogact/scripts/cogact_pick_coke_can_variant_agg.sh.
    """
    configs = []
    coke_opts = ["lr_switch=True", "upright=True", "laid_vertically=True"]

    def add(scene_name, env_name="GraspSingleOpenedCokeCanInScene-v0", tag="base", extra=None):
        for coke_opt in coke_opts:
            key, val = coke_opt.split("=")
            extra_kwargs = {key: val.lower() == "true"}
            if extra:
                extra_kwargs.update(extra)
            cfg = build_args(
                env_name=env_name,
                scene_name=scene_name,
                urdf_version=None,
                robot_init_x="0.35 0.35 1",
                robot_init_y="0.20 0.20 1",
                rgb_overlay_path=None,
                max_episode_steps=80,
                ckpt_path=ckpt_path,
                obj_init_x_range="-0.35 -0.12 5",
                obj_init_y_range="-0.02 0.42 5",
                extra_env_kwargs=extra_kwargs,
            )
            configs.append((f"pick/va/{tag}/{coke_opt}", cfg))

    add("google_pick_coke_can_1_v4", tag="base")
    for scene in ("Baked_sc1_staging_objaverse_cabinet1_h870", "Baked_sc1_staging_objaverse_cabinet2_h870"):
        add(scene, tag=f"table_texture/{scene}")
    for extra in ({"distractor_config": "default"}, {"distractor_config": "more"}):
        tag = "distractor_more" if extra["distractor_config"] == "more" else "distractor"
        # The official script switches to the distractor env and passes no flag
        # for the first distractor run; represent that with the env change only.
        extra_arg = {} if extra["distractor_config"] == "default" else {"distractor_config": "more"}
        add("google_pick_coke_can_1_v4", env_name="GraspSingleOpenedCokeCanDistractorInScene-v0", tag=tag, extra=extra_arg)
    for scene in ("google_pick_coke_can_1_v4_alt_background", "google_pick_coke_can_1_v4_alt_background_2"):
        add(scene, tag=f"background/{scene}")
    for light_key in ("slightly_darker_lighting", "slightly_brighter_lighting"):
        add("google_pick_coke_can_1_v4", tag=f"lighting/{light_key}", extra={light_key: True})
    for env_name in ("GraspSingleOpenedCokeCanAltGoogleCameraInScene-v0", "GraspSingleOpenedCokeCanAltGoogleCamera2InScene-v0"):
        add("google_pick_coke_can_1_v4", env_name=env_name, tag=f"camera/{env_name}")
    return configs


def get_move_va_configs(ckpt_path):
    """Generate CogACT Google Robot Move-Near Variant Aggregation configs."""
    configs = []

    def add(scene_name, env_name="MoveNearGoogleInScene-v0", tag="base", extra=None):
        cfg = build_args(
            env_name=env_name,
            scene_name=scene_name,
            urdf_version=None,
            robot_init_x="0.35 0.35 1",
            robot_init_y="0.21 0.21 1",
            rgb_overlay_path=None,
            max_episode_steps=80,
            ckpt_path=ckpt_path,
            obj_variation_mode="episode",
            obj_init_x_range="episode",
            obj_init_y_range="episode",
            robot_init_rot_rpy_range="0 0 1 0 0 1 -0.09 -0.09 1",
            extra_env_kwargs=extra or {},
        )
        cfg.obj_episode_range = (0, 60)
        configs.append((f"move/va/{tag}", cfg))

    add("google_pick_coke_can_1_v4", tag="base")
    add("google_pick_coke_can_1_v4", tag="no_distractor", extra={"no_distractor": True})
    for scene in ("google_pick_coke_can_1_v4_alt_background", "google_pick_coke_can_1_v4_alt_background_2"):
        add(scene, tag=f"background/{scene}")
    add("google_pick_coke_can_1_v4", tag="lighting/slightly_darker", extra={"slightly_darker_lighting": True})
    add("google_pick_coke_can_1_v4", tag="lighting/slightly_brighter", extra={"slightly_brighter_lighting": True})
    for scene in ("Baked_sc1_staging_objaverse_cabinet1_h870", "Baked_sc1_staging_objaverse_cabinet2_h870"):
        add(scene, tag=f"table_texture/{scene}")
    for env_name in ("MoveNearAltGoogleCameraInScene-v0", "MoveNearAltGoogleCamera2InScene-v0"):
        add("google_pick_coke_can_1_v4", env_name=env_name, tag=f"camera/{env_name}")
    return configs


def get_drawer_va_configs(ckpt_path):
    """Generate CogACT Google Robot drawer Variant Aggregation configs."""
    configs = []
    envs = [
        "OpenTopDrawerCustomInScene-v0", "OpenMiddleDrawerCustomInScene-v0",
        "OpenBottomDrawerCustomInScene-v0", "CloseTopDrawerCustomInScene-v0",
        "CloseMiddleDrawerCustomInScene-v0", "CloseBottomDrawerCustomInScene-v0",
    ]

    def add(scene_name, tag="base", extra=None):
        for env_name in envs:
            cfg = build_args(
                env_name=env_name,
                scene_name=scene_name,
                urdf_version=None,
                robot_init_x="0.65 0.85 3",
                robot_init_y="-0.2 0.2 3",
                rgb_overlay_path=None,
                max_episode_steps=113,
                ckpt_path=ckpt_path,
                enable_raytracing=True,
                obj_init_x_range="0 0 1",
                obj_init_y_range="0 0 1",
                extra_env_kwargs=extra or {},
            )
            configs.append((f"drawer/va/{tag}/{env_name}", cfg))

    add("frl_apartment_stage_simple", tag="base")
    for scene in ("modern_bedroom_no_roof", "modern_office_no_roof"):
        add(scene, tag=f"background/{scene}")
    add("frl_apartment_stage_simple", tag="lighting/brighter", extra={"light_mode": "brighter"})
    add("frl_apartment_stage_simple", tag="lighting/darker", extra={"light_mode": "darker"})
    add("frl_apartment_stage_simple", tag="station/mk_station2", extra={"station_name": "mk_station2"})
    add("frl_apartment_stage_simple", tag="station/mk_station3", extra={"station_name": "mk_station3"})
    return configs


def get_apple_va_configs(ckpt_path):
    """Generate CogACT Google Robot place-apple Variant Aggregation configs."""
    configs = []

    def add(scene_name, tag="base", extra=None):
        kwargs = {"model_ids": "apple"}
        if extra:
            kwargs.update(extra)
        cfg = build_args(
            env_name="PlaceIntoClosedTopDrawerCustomInScene-v0",
            scene_name=scene_name,
            urdf_version=None,
            robot_init_x="0.65 0.65 1",
            robot_init_y="-0.2 0.2 3",
            rgb_overlay_path=None,
            max_episode_steps=200,
            ckpt_path=ckpt_path,
            enable_raytracing=True,
            obj_init_x_range="-0.08 -0.02 3",
            obj_init_y_range="-0.02 0.08 3",
            extra_env_kwargs=kwargs,
        )
        configs.append((f"apple/va/{tag}", cfg))

    add("frl_apartment_stage_simple", tag="base")
    for scene in ("modern_bedroom_no_roof", "modern_office_no_roof"):
        add(scene, tag=f"background/{scene}")
    add("frl_apartment_stage_simple", tag="lighting/brighter", extra={"light_mode": "brighter"})
    add("frl_apartment_stage_simple", tag="lighting/darker", extra={"light_mode": "darker"})
    add("frl_apartment_stage_simple", tag="station/mk_station2", extra={"station_name": "mk_station2"})
    add("frl_apartment_stage_simple", tag="station/mk_station3", extra={"station_name": "mk_station3"})
    return configs


def validate_variant_aggregation(configs, tasks):
    expected = {"pick": 825, "move": 600, "drawer": 378, "apple": 189}
    summary = summarize_configs(configs)
    for task in tasks:
        got = int(summary.get(task, {}).get("trials", 0))
        if got != expected[task]:
            raise RuntimeError(
                f"Task {task} has {got} trials, expected {expected[task]} for Google Robot Variant Aggregation."
            )
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/CogACT-Base/checkpoints/CogACT-Base.pt")
    p.add_argument("--tasks", nargs="+", default=["drawer", "apple"])
    p.add_argument("--eval_stage", choices=["visual_matching", "variant_aggregation"], default="visual_matching")
    p.add_argument("--output", default="../outputs/cogact_simpler/eval/visual_matching")
    p.add_argument("--apple_eval_mode", choices=["official_vm", "extended_episode_sweep"],
                   default="official_vm",
                   help="Apple eval mode: official_vm=108 trials (default), extended_episode_sweep=1440 trials")
    p.add_argument("--allow_extended_apple", action="store_true",
                   help="Allow the non-official 1440-trial apple episode sweep for debugging only.")
    p.add_argument("--dry_run", action="store_true",
                   help="Only enumerate configs/trials and exit before loading the model.")
    p.add_argument("--verbose_steps", action="store_true",
                   help="Keep SIMPLER per-step stdout. Default suppresses it and prints config-level progress only.")
    p.add_argument("--pick_limit_configs", type=int, default=None,
                   help="Debug only: keep the first N pick configs after official enumeration.")
    p.add_argument("--cogact_gripper_update_each_step", action="store_true",
                   help="Debug only: update CogACT google-robot gripper reference every step, matching the Octo wrapper behavior.")
    p.add_argument("--gate_checkpoint", default="",
                   help="Optional CogACT single-view Gate checkpoint for online pruning.")
    p.add_argument("--prune_rate", type=float, default=0.0,
                   help="Prune rate used with --gate_checkpoint, e.g. 0.70.")
    p.add_argument("--lambda_redundancy", type=float, default=0.04,
                   help="Single-view spatial redundancy coefficient for Gate pruning.")
    args_cli = p.parse_args()

    # ── Gather configs ────────────────────────────────────────────
    all_configs = []
    if args_cli.eval_stage == "variant_aggregation":
        if "pick" in args_cli.tasks:
            all_configs += get_pick_va_configs(args_cli.ckpt)
        if "move" in args_cli.tasks:
            all_configs += get_move_va_configs(args_cli.ckpt)
        if "drawer" in args_cli.tasks:
            all_configs += get_drawer_va_configs(args_cli.ckpt)
        if "apple" in args_cli.tasks:
            all_configs += get_apple_va_configs(args_cli.ckpt)
    else:
        if "pick" in args_cli.tasks:
            pick_configs = get_pick_configs(args_cli.ckpt)
            if args_cli.pick_limit_configs is not None:
                pick_configs = pick_configs[: args_cli.pick_limit_configs]
            all_configs += pick_configs
        if "move" in args_cli.tasks:
            all_configs += get_move_configs(args_cli.ckpt)
        if "drawer" in args_cli.tasks:
            all_configs += get_drawer_configs(args_cli.ckpt)
        if "apple" in args_cli.tasks:
            all_configs += get_apple_configs(args_cli.ckpt, mode=args_cli.apple_eval_mode, allow_extended=args_cli.allow_extended_apple)

    if args_cli.eval_stage == "variant_aggregation":
        summary = validate_variant_aggregation(all_configs, args_cli.tasks)
    elif args_cli.pick_limit_configs is None:
        summary = validate_official_vm(all_configs, args_cli.tasks)
    else:
        summary = summarize_configs(all_configs)
    total_configs = len(all_configs)
    total_trials = sum(item["trials"] for item in summary.values())
    print(f"[batch_eval] {total_configs} configs / {total_trials} trials to evaluate", flush=True)
    for name in ["pick", "move", "drawer", "apple"]:
        if name in summary:
            print(f"  {name}: {summary[name]['configs']} configs / {summary[name]['trials']} trials", flush=True)
    if args_cli.dry_run:
        print("[batch_eval] dry_run complete; model not loaded.", flush=True)
        return

    # ── Load model ONCE ───────────────────────────────────────────
    print(f"[batch_eval] Loading CogACT from {args_cli.ckpt} ...", flush=True)
    t0 = time.time()
    if args_cli.cogact_gripper_update_each_step:
        os.environ["COGACT_GRIPPER_UPDATE_EACH_STEP"] = "1"
    from simpler_env.policies.sim_cogact import CogACTInference
    model = CogACTInference(
        saved_model_path=args_cli.ckpt,
        policy_setup="google_robot",
        action_scale=1.0,
        action_model_type="DiT-B",
        cfg_scale=1.5,
        use_bf16=True,
    )
    if args_cli.gate_checkpoint:
        from code_for_analysis.cogact_pruning.cogact_gate_pruned_policy import attach_pruned_predict

        if float(args_cli.prune_rate) <= 0.0:
            raise ValueError("--prune_rate must be positive when --gate_checkpoint is set")
        attach_pruned_predict(
            model,
            args_cli.gate_checkpoint,
            prune_rate=float(args_cli.prune_rate),
            lambda_redundancy=float(args_cli.lambda_redundancy),
        )
        print(
            f"[batch_eval] Gate pruning enabled: checkpoint={args_cli.gate_checkpoint} "
            f"prune_rate={args_cli.prune_rate} lambda_redundancy={args_cli.lambda_redundancy}",
            flush=True,
        )
    print(f"[batch_eval] Model loaded in {time.time()-t0:.0f}s", flush=True)

    from simpler_env.evaluation.maniskill2_evaluator import maniskill2_evaluator

    # ── Run batch ─────────────────────────────────────────────────
    results = {}
    t_start = time.time()
    for idx, (name, cfg) in enumerate(all_configs):
        t_cfg = time.time()
        if args_cli.verbose_steps:
            success_arr = maniskill2_evaluator(model, cfg)
        else:
            with open(os.devnull, "w", encoding="utf-8") as devnull, contextlib.redirect_stdout(devnull):
                success_arr = maniskill2_evaluator(model, cfg)
        avg = float(np.mean(success_arr))
        elapsed_cfg = time.time() - t_cfg
        results[name] = {"avg_success": avg, "n_episodes": len(success_arr), "elapsed_s": elapsed_cfg}
        eta = (total_configs - idx - 1) * (time.time() - t_start) / max(1, idx + 1)
        msg = f"[{idx+1}/{total_configs}] {name} → {avg:.3f} ({len(success_arr)}ep, {elapsed_cfg:.0f}s) | ETA {eta/60:.0f}min"
        print(msg, flush=True)
        sys.stdout.flush()

    # ── Summary ───────────────────────────────────────────────────
    total_elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"BATCH EVAL COMPLETE — {total_elapsed/60:.1f}min total")
    print(f"{'='*60}")
    for task_name in ["pick", "move", "drawer", "apple"]:
        task_results = {k: v for k, v in results.items() if k.startswith(task_name)}
        if task_results:
            episodes = sum(int(v["n_episodes"]) for v in task_results.values())
            weighted_success = sum(float(v["avg_success"]) * int(v["n_episodes"]) for v in task_results.values())
            avg = weighted_success / max(1, episodes)
            n_configs = len(task_results)
            print(f"  {task_name}: avg={avg:.4f} over {n_configs} configs / {episodes} trials")
    gate_stats = None
    if hasattr(model, "_starvla_gate_prune_stats"):
        s = model._starvla_gate_prune_stats
        def _mean(x):
            return float(np.mean(x)) if x else None
        gate_stats = {
            "gate_projector_score_ms": _mean(s.gate_ms),
            "pruned_vlm_ms": _mean(s.pruned_vlm_ms),
            "action_head_ms": _mean(s.action_head_ms),
            "sum_cuda_events_ms": _mean(s.total_predict_ms),
            "keep_tokens": _mean(s.keep_tokens),
        }

    # Save results
    os.makedirs(args_cli.output, exist_ok=True)
    out_path = os.path.join(args_cli.output, f"batch_eval_results_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(out_path, "w") as f:
        json.dump({"results": results, "total_elapsed_s": total_elapsed, "config_summary": summary, "gate_stats": gate_stats},
                  f, indent=2, default=str)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
