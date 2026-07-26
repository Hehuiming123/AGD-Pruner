#!/usr/bin/env python3
"""Visualize fixed-budget complementary selector masks on RLDS frames.

This is an offline diagnostic tool. It does not run LIBERO rollouts; it replays
sampled RLDS frames, computes Gate scores before the LLM, applies the requested
fixed-budget selectors, and writes MP4 comparisons against the V1-new Gate
per-camera Top-K baseline.
"""

from __future__ import annotations

import argparse
import html
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import imageio
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.complementary_selector import (
    ComplementarySelectorConfig,
    ComplementarySelectorState,
    complementary_select_mask,
)
from causal_pruning.common.gate import load_checkpoint, make_gate_metadata
from causal_pruning.common.masks import topk_mask
from causal_pruning.common.openvla_pruning_model import OpenVLAPruningModel, checkpoint_for_suite
from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes


METHOD_CONFIGS = {
    "gate_mmr": ComplementarySelectorConfig(enable_redundancy=True),
    "gate_view": ComplementarySelectorConfig(enable_view_complement=True),
    "gate_mmr_view": ComplementarySelectorConfig(enable_redundancy=True, enable_view_complement=True),
    "gate_mmr_view_floor": ComplementarySelectorConfig(enable_redundancy=True, enable_view_complement=True),
    "gate_mmr_view_mem": ComplementarySelectorConfig(
        enable_redundancy=True,
        enable_view_complement=True,
        enable_temporal_memory=True,
    ),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", required=True)
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--gate_checkpoint", required=True)
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--episodes", nargs="*", type=int, default=None)
    p.add_argument("--num_episodes", type=int, default=2)
    p.add_argument("--max_frames", type=int, default=12)
    p.add_argument("--keep_ratios", nargs="+", type=float, default=[0.3, 0.1])
    p.add_argument("--methods", nargs="+", default=["gate_mmr_view", "gate_mmr_view_mem"])
    p.add_argument("--candidate_ratio", type=float, default=2.0)
    p.add_argument("--lambda_redundancy", type=float, default=0.10)
    p.add_argument("--lambda_view", type=float, default=0.05)
    p.add_argument("--lambda_memory", type=float, default=0.10)
    p.add_argument("--memory_decay", type=float, default=0.80)
    p.add_argument("--memory_neighbor_radius", type=float, default=0.08)
    p.add_argument("--min_tokens_per_view", type=int, default=-1)
    p.add_argument("--min_view_budget_share", type=float, default=0.20)
    p.add_argument("--fps", type=int, default=6)
    p.add_argument("--alpha", type=float, default=0.70)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16")
    return p.parse_args()


def grid_shape(n: int) -> tuple[int, int]:
    h = int(round(np.sqrt(n)))
    w = int(np.ceil(n / max(1, h)))
    if h * w < n:
        h += 1
    return h, w


def overlay_compare(image: np.ndarray, comp_keep: np.ndarray, gate_keep: np.ndarray, alpha: float) -> np.ndarray:
    """Overlay comp-vs-gate masks for one camera.

    Gray: both prune.
    Red: complementary prunes but Gate keeps.
    Blue: Gate prunes but complementary keeps.
    Green outline: both keep.
    """
    img = image.copy()
    h, w = img.shape[:2]
    n = int(comp_keep.size)
    gh, gw = grid_shape(n)
    overlay = img.copy()
    comp_prune = ~comp_keep.astype(bool)
    gate_prune = ~gate_keep.astype(bool)
    both_prune = comp_prune & gate_prune
    comp_only_prune = comp_prune & ~gate_prune
    gate_only_prune = gate_prune & ~comp_prune
    both_keep = ~comp_prune & ~gate_prune
    colors = {
        "both_prune": np.array([55, 55, 55], dtype=np.uint8),
        "comp_only_prune": np.array([245, 42, 42], dtype=np.uint8),
        "gate_only_prune": np.array([35, 105, 255], dtype=np.uint8),
    }
    for idx in range(n):
        y = idx // gw
        x = idx % gw
        x0 = int(round(x * w / gw))
        x1 = int(round((x + 1) * w / gw))
        y0 = int(round(y * h / gh))
        y1 = int(round((y + 1) * h / gh))
        color = None
        if both_prune[idx]:
            color = colors["both_prune"]
        elif comp_only_prune[idx]:
            color = colors["comp_only_prune"]
        elif gate_only_prune[idx]:
            color = colors["gate_only_prune"]
        if color is not None:
            overlay[y0:y1, x0:x1] = (
                (1.0 - alpha) * overlay[y0:y1, x0:x1].astype(np.float32)
                + alpha * color.astype(np.float32)
            ).astype(np.uint8)
        elif both_keep[idx]:
            cv2.rectangle(overlay, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), (40, 220, 80), 1)
    return overlay


def add_text(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    h, w = frame.shape[:2]
    bar_h = 22 + 20 * len(lines)
    canvas = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas[:h] = frame
    canvas[h:] = 245
    y = h + 23
    for line in lines:
        cv2.putText(canvas, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
        y += 20
    return canvas


def method_config(name: str, args) -> ComplementarySelectorConfig:
    cfg = METHOD_CONFIGS[name]
    return ComplementarySelectorConfig(
        enable_redundancy=cfg.enable_redundancy,
        enable_view_complement=cfg.enable_view_complement,
        enable_temporal_memory=cfg.enable_temporal_memory,
        candidate_ratio=args.candidate_ratio,
        lambda_redundancy=args.lambda_redundancy,
        lambda_view=args.lambda_view,
        lambda_memory=args.lambda_memory,
        memory_decay=args.memory_decay,
        memory_neighbor_radius=args.memory_neighbor_radius,
        min_tokens_per_view=args.min_tokens_per_view,
        min_view_budget_share=args.min_view_budget_share,
    )


def load_records(label_dir: Path, suite: str):
    path = label_dir / f"gradient_labels_{suite}.pkl"
    with path.open("rb") as f:
        return pickle.load(f)


def group_records(records):
    grouped = defaultdict(list)
    for rec in records:
        grouped[int(rec["episode_index"])].append(rec)
    for ep in grouped:
        grouped[ep].sort(key=lambda r: int(r["step_index"]))
    return grouped


def render_frame(images, gate_keep, comp_keep, n_vis, method, keep_ratio, rec, info, alpha):
    per = n_vis // 2
    panels = []
    for cam, name in enumerate(["agentview", "wrist"]):
        lo, hi = cam * per, (cam + 1) * per
        panel = overlay_compare(images[cam], comp_keep[lo:hi], gate_keep[lo:hi], alpha)
        cv2.putText(panel, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(panel)
    frame = np.concatenate(panels, axis=1)
    gate_prune = ~gate_keep
    comp_prune = ~comp_keep
    both = int((gate_prune & comp_prune).sum())
    red = int((comp_prune & ~gate_prune).sum())
    blue = int((gate_prune & ~comp_prune).sum())
    vbud = info.get("view_budgets", {})
    lines = [
        f"{method} vs V1-new Gate | ep={rec['episode_index']} step={rec['step_index']} keep={keep_ratio:.2f}",
        f"gray both prune={both} | red comp-prunes/gate-keeps={red} | blue comp-keeps/gate-prunes={blue}",
        f"kept={int(comp_keep.sum())}/{n_vis} | view_budgets={vbud} | temporal_iou={info.get('temporal_iou', -1):.3f}",
    ]
    return add_text(frame, lines)


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = load_records(Path(args.label_dir), args.suite)
    grouped = group_records(records)
    episodes = args.episodes if args.episodes is not None else sorted(grouped)[: args.num_episodes]

    gate, _ = load_checkpoint(args.gate_checkpoint, device=args.device)
    model = OpenVLAPruningModel(
        checkpoint_for_suite(args.suite, args.pretrained_checkpoint),
        suite=args.suite,
        device=args.device,
        dtype=args.dtype,
    )
    _, _, ds = iter_rlds_episodes(args.data_dir, args.suite)
    wanted = set(int(e) for e in episodes)
    episode_steps = {}
    for ep_idx, episode in enumerate(ds):
        if int(ep_idx) in wanted:
            episode_steps[int(ep_idx)] = list(episode["steps"])
        if len(episode_steps) == len(wanted):
            break

    written = []
    with torch.no_grad():
        for keep in args.keep_ratios:
            for method in args.methods:
                if method not in METHOD_CONFIGS:
                    raise ValueError(f"Unknown complementary method: {method}")
                for ep in episodes:
                    if ep not in grouped or ep not in episode_steps:
                        print(f"[WARN] missing episode {ep}")
                        continue
                    cfg = method_config(method, args)
                    state = ComplementarySelectorState() if cfg.enable_temporal_memory else None
                    frames = []
                    used_records = grouped[ep][: args.max_frames]
                    for rec in used_records:
                        payload = extract_step_payload(episode_steps[ep][int(rec["step_index"])])
                        if payload is None:
                            continue
                        prep = model.prepare(payload["images"], payload["instruction"], payload["state"])
                        pos, cam = make_gate_metadata(prep.n_vis, model.num_images, prep.projected_vision.device)
                        logits = gate(
                            prep.projected_vision[:, : prep.n_vis, :],
                            pos.unsqueeze(0),
                            cam.unsqueeze(0),
                            prep.instr_embed,
                            None if prep.proprio is None else torch.tensor(prep.proprio, device=prep.projected_vision.device).unsqueeze(0),
                        )
                        scores = logits.detach().float()[0]
                        cam_np = cam.detach().cpu().numpy()
                        gate_keep = topk_mask(scores.detach().cpu().numpy(), keep, cam_np, per_camera=True)
                        comp_keep, info = complementary_select_mask(
                            prep.projected_vision[:, : prep.n_vis],
                            scores,
                            keep,
                            cam,
                            positions=pos,
                            state=state,
                            reset=False,
                            config=cfg,
                        )
                        frames.append(render_frame(payload["images"], gate_keep, comp_keep, prep.n_vis, method, keep, rec, info, args.alpha))
                    if not frames:
                        continue
                    video_name = f"{args.suite}_ep{ep:04d}_{method}_vs_gate_keep{keep:.2f}.mp4"
                    video_path = out / video_name
                    writer = imageio.get_writer(video_path, fps=args.fps, codec="libx264", quality=8)
                    try:
                        for frame in frames:
                            writer.append_data(frame)
                    finally:
                        writer.close()
                    written.append((video_name, str(used_records[0].get("instruction", "")), len(frames)))
                    print(video_path)

    cards = [
        "<html><body><h1>Complementary Selector Visualization</h1>",
        "<p>Gray: both prune. Red: complementary prunes but V1-new Gate keeps. Blue: complementary keeps but V1-new Gate prunes. Green outline: both keep.</p>",
    ]
    for name, instr, nframes in written:
        cards.append(
            f"<h2>{html.escape(name)} ({nframes} frames)</h2>"
            f"<p>{html.escape(instr)}</p>"
            f"<video src='{html.escape(name)}' controls loop muted width='720'></video>"
        )
    cards.append("</body></html>")
    (out / "index.html").write_text("\n".join(cards), encoding="utf-8")
    print(out / "index.html")


if __name__ == "__main__":
    main()
