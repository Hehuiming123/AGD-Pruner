#!/usr/bin/env python3
"""Render V1.1 spatial vs V1.2 temporal-spatial selection videos."""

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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.masks import (
    TemporalMaskState,
    make_cam_ids,
    spatial_coherent_mask,
    temporal_spatial_mask,
)
from causal_pruning.common.visualize_compare_pruning_video import add_text, decode_record_image, overlay_compare


CAM_INDEX = {"agentview": 0, "wrist": 1}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", required=True)
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--episodes", nargs="*", type=int, default=None)
    p.add_argument("--num_episodes", type=int, default=3)
    p.add_argument("--keep_ratio", type=float, default=0.5)
    p.add_argument("--score_key", default="causal_scores_log1p_sum_norm")
    p.add_argument("--camera", choices=["agentview", "wrist", "both"], default="both")
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--alpha", type=float, default=0.70)
    p.add_argument("--spatial_alpha", type=float, default=0.8)
    p.add_argument("--local_window", type=int, default=3)
    p.add_argument("--seed_ratio", type=float, default=0.7)
    p.add_argument("--ema_beta", type=float, default=0.7)
    p.add_argument("--persist_ratio", type=float, default=0.1)
    p.add_argument("--max_frames", type=int, default=None)
    p.add_argument("--draw_grid", action="store_true")
    p.add_argument("--no_text", action="store_true")
    return p.parse_args()


def masks_for_episode(records, args):
    state = TemporalMaskState()
    out = []
    prev_v11 = None
    prev_v12 = None
    for k, rec in enumerate(records):
        scores = np.asarray(rec[args.score_key], dtype=np.float32).reshape(-1)
        cam_ids = make_cam_ids(scores.size, num_cams=2)
        v11 = spatial_coherent_mask(
            scores,
            args.keep_ratio,
            cam_ids,
            per_camera=True,
            alpha=args.spatial_alpha,
            local_window=args.local_window,
            seed_ratio=args.seed_ratio,
        )
        v12, _, temporal_iou = temporal_spatial_mask(
            scores,
            args.keep_ratio,
            cam_ids,
            state=state,
            reset=k == 0,
            per_camera=True,
            alpha=args.spatial_alpha,
            local_window=args.local_window,
            seed_ratio=args.seed_ratio,
            ema_beta=args.ema_beta,
            persist_ratio=args.persist_ratio,
        )
        v11_iou = -1.0 if prev_v11 is None else float(np.logical_and(prev_v11, v11).sum() / max(1, np.logical_or(prev_v11, v11).sum()))
        v12_iou = -1.0 if prev_v12 is None else float(np.logical_and(prev_v12, v12).sum() / max(1, np.logical_or(prev_v12, v12).sum()))
        prev_v11 = v11.copy()
        prev_v12 = v12.copy()
        out.append((rec, v11, v12, v11_iou, v12_iou, temporal_iou))
    return out


def build_frame(item, args, payload_cache: dict | None = None) -> np.ndarray:
    rec, v11_keep, v12_keep, v11_iou, v12_iou, temporal_iou = item
    per = v11_keep.size // 2
    cams = [0, 1] if args.camera == "both" else [CAM_INDEX[args.camera]]
    panels = []
    for cam in cams:
        img = decode_record_image(rec, cam, payload_cache=payload_cache)
        lo, hi = cam * per, (cam + 1) * per
        panel = overlay_compare(
            img,
            v12_keep[lo:hi],
            v11_keep[lo:hi],
            alpha=args.alpha,
            draw_grid=args.draw_grid,
        )
        if args.camera == "both":
            cv2.putText(
                panel,
                "agentview" if cam == 0 else "wrist",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        panels.append(panel)
    frame = np.concatenate(panels, axis=1) if args.camera == "both" else panels[0]
    if not args.no_text:
        v11_prune = ~v11_keep
        v12_prune = ~v12_keep
        both = int((v12_prune & v11_prune).sum())
        red = int((v12_prune & ~v11_prune).sum())
        blue = int((v11_prune & ~v12_prune).sum())
        overlap = float((v11_keep & v12_keep).sum() / max(1, v11_keep.sum()))
        lines = [
            f"ep={rec['episode_index']} step={rec['step_index']} keep={args.keep_ratio:.2f} score={args.score_key}",
            f"gray both prune={both} | red V1.2-only prune={red} | blue V1.1-only prune={blue} | keep overlap={overlap:.3f}",
            f"temporal mask IoU: V1.1={v11_iou:.3f} V1.2={v12_iou:.3f}",
        ]
        frame = add_text(frame, lines)
    return frame


def write_video(items, args, out_path: Path, payload_cache: dict | None = None):
    if args.max_frames is not None:
        items = items[: args.max_frames]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out_path, fps=args.fps, codec="libx264", quality=8)
    try:
        for item in items:
            writer.append_data(build_frame(item, args, payload_cache=payload_cache))
    finally:
        writer.close()
    return items


def safe(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)


def main():
    args = parse_args()
    label_path = Path(args.label_dir) / f"gradient_labels_{args.suite}.pkl"
    records = pickle.load(open(label_path, "rb"))
    payload_cache = {"data_dir": args.data_dir}
    grouped = defaultdict(list)
    skipped = 0
    for rec in records:
        if args.score_key not in rec:
            skipped += 1
            continue
        grouped[int(rec["episode_index"])].append(rec)

    episodes = args.episodes if args.episodes is not None else sorted(grouped)[: args.num_episodes]
    out = Path(args.output_dir)
    written = []
    for ep in episodes:
        if ep not in grouped:
            print(f"[WARN] missing usable episode {ep}")
            continue
        ordered = sorted(grouped[ep], key=lambda r: (int(r.get("step_index", 0)), int(r.get("sample_rank_in_episode", 0))))
        items = masks_for_episode(ordered, args)
        name = f"{args.suite}_ep{ep:04d}_keep{args.keep_ratio:.2f}_v11_vs_v12_{safe(args.score_key)}_{args.camera}.mp4"
        used = write_video(items, args, out / name, payload_cache=payload_cache)
        written.append((out / name, used[0][0].get("instruction", ""), len(used)))
        print(out / name)

    cards = [
        "<html><body><h1>V1.1 Spatial vs V1.2 Temporal-Spatial Selection</h1>",
        "<p>Gray: both prune. Red: V1.2 prunes but V1.1 keeps. Blue: V1.1 prunes but V1.2 keeps. Green outline: both keep.</p>",
    ]
    if skipped:
        cards.append(f"<p>Skipped {skipped} records with missing score_key.</p>")
    for path, instruction, nframes in written:
        cards.append(
            f"<h2>{html.escape(path.name)} ({nframes} frames)</h2>"
            f"<p>{html.escape(str(instruction))}</p>"
            f"<video src='{html.escape(path.name)}' controls loop muted width='960'></video>"
        )
    cards.append("</body></html>")
    (out / "index.html").write_text("\n".join(cards), encoding="utf-8")
    print(out / "index.html")


if __name__ == "__main__":
    main()
