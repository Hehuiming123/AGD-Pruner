#!/usr/bin/env python3
"""Render before/after videos for V1 vs V1.1 spatial-coherent selection.

Color convention:
  - dark gray: both V1 and V1.1 prune this token
  - red: V1.1 prunes, original V1 keeps
  - blue: original V1 prunes, V1.1 keeps
  - green outline: both keep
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.masks import make_cam_ids, spatial_coherent_mask, topk_mask
from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes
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
    p.add_argument("--max_frames", type=int, default=None)
    p.add_argument("--draw_grid", action="store_true")
    p.add_argument("--no_text", action="store_true")
    return p.parse_args()


def make_masks(scores: np.ndarray, keep_ratio: float, args):
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    cam_ids = make_cam_ids(scores.size, num_cams=2)
    v1_keep = topk_mask(scores, keep_ratio, cam_ids=cam_ids, per_camera=True)
    v11_keep = spatial_coherent_mask(
        scores,
        keep_ratio,
        cam_ids=cam_ids,
        per_camera=True,
        alpha=float(args.spatial_alpha),
        local_window=int(args.local_window),
        seed_ratio=float(args.seed_ratio),
        local_expansion=True,
    )
    return v1_keep, v11_keep


def build_frame(rec, args, payload_cache: dict | None = None) -> np.ndarray:
    scores = np.asarray(rec[args.score_key], dtype=np.float32).reshape(-1)
    v1_keep, v11_keep = make_masks(scores, args.keep_ratio, args)
    per = scores.size // 2

    cams = [0, 1] if args.camera == "both" else [CAM_INDEX[args.camera]]
    panels = []
    for cam in cams:
        img = decode_record_image(rec, cam, payload_cache=payload_cache)
        lo, hi = cam * per, (cam + 1) * per
        panel = overlay_compare(
            img,
            v11_keep[lo:hi],
            v1_keep[lo:hi],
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
        v1_prune = ~v1_keep
        v11_prune = ~v11_keep
        both = int((v11_prune & v1_prune).sum())
        red = int((v11_prune & ~v1_prune).sum())
        blue = int((v1_prune & ~v11_prune).sum())
        overlap = float((v1_keep & v11_keep).sum() / max(1, v1_keep.sum()))
        lines = [
            f"ep={rec['episode_index']} step={rec['step_index']} keep={args.keep_ratio:.2f} score={args.score_key}",
            f"gray both prune={both} | red V1.1-only prune={red} | blue V1-only prune={blue} | keep overlap={overlap:.3f}",
        ]
        frame = add_text(frame, lines)
    return frame


def write_video(records, args, out_path: Path, payload_cache: dict | None = None):
    ordered = sorted(records, key=lambda r: (int(r.get("step_index", 0)), int(r.get("sample_rank_in_episode", 0))))
    if args.max_frames is not None:
        ordered = ordered[: args.max_frames]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out_path, fps=args.fps, codec="libx264", quality=8)
    try:
        for rec in ordered:
            writer.append_data(build_frame(rec, args, payload_cache=payload_cache))
    finally:
        writer.close()
    return ordered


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
        name = f"{args.suite}_ep{ep:04d}_keep{args.keep_ratio:.2f}_v1_vs_v11_{safe(args.score_key)}_{args.camera}.mp4"
        used = write_video(grouped[ep], args, out / name, payload_cache=payload_cache)
        written.append((out / name, used[0].get("instruction", ""), len(used)))
        print(out / name)

    cards = [
        "<html><body><h1>V1 vs V1.1 Spatial-Coherent Selection</h1>",
        "<p>Gray: both prune. Red: V1.1 prunes but V1 keeps. Blue: V1 prunes but V1.1 keeps. Green outline: both keep.</p>",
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
