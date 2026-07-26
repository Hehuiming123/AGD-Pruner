#!/usr/bin/env python3
"""Render videos comparing two pruning-score masks on saved OpenVLA-OFT labels.

Color convention:
  - dark gray: both methods prune this token
  - red: primary method prunes, comparison method keeps
  - blue: comparison method prunes, primary method keeps
  - transparent / green outline: both methods keep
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

from causal_pruning.common.masks import topk_mask
from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes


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
    p.add_argument("--primary_key", default="causal_scores_log1p_sum_norm")
    p.add_argument("--compare_key", default="action_attention_scores")
    p.add_argument("--compare_name", default=None)
    p.add_argument("--camera", choices=["agentview", "wrist", "both"], default="agentview")
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--alpha", type=float, default=0.70)
    p.add_argument("--max_frames", type=int, default=None)
    p.add_argument("--draw_grid", action="store_true")
    p.add_argument("--no_text", action="store_true")
    return p.parse_args()


def decode_record_image(rec, cam: int, payload_cache: dict | None = None) -> np.ndarray:
    raw = rec.get("images", [None, None])[cam]
    if raw is not None:
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Failed to decode JPEG image from label record.")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if payload_cache is None:
        raise ValueError("Record has no saved image bytes and no RLDS fallback cache was provided.")
    key = (rec["suite"], int(rec["episode_index"]))
    if key not in payload_cache:
        _, _, ds = iter_rlds_episodes(payload_cache["data_dir"], rec["suite"])
        for i, ep in enumerate(ds):
            if i == int(rec["episode_index"]):
                payload_cache[key] = list(ep["steps"])
                break
    if key not in payload_cache:
        raise IndexError(f"Missing RLDS episode {key}")
    payload = extract_step_payload(payload_cache[key][int(rec["step_index"])])
    if payload is None:
        raise ValueError(f"Failed to decode RLDS payload for {key} step={rec['step_index']}")
    return payload["images"][cam]


def make_cam_ids(n_vis: int, num_cams: int = 2) -> np.ndarray:
    per = n_vis // num_cams
    cam_ids = np.repeat(np.arange(num_cams, dtype=np.int64), per)
    if cam_ids.size < n_vis:
        cam_ids = np.pad(cam_ids, (0, n_vis - cam_ids.size), constant_values=num_cams - 1)
    return cam_ids


def score_mask(scores: np.ndarray, keep_ratio: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    return topk_mask(scores, keep_ratio, cam_ids=make_cam_ids(scores.size), per_camera=True)


def grid_shape(n: int) -> tuple[int, int]:
    h = int(round(np.sqrt(n)))
    w = int(np.ceil(n / max(1, h)))
    if h * w < n:
        h += 1
    return h, w


def overlay_compare(
    image: np.ndarray,
    primary_keep: np.ndarray,
    compare_keep: np.ndarray,
    alpha: float,
    draw_grid: bool,
) -> np.ndarray:
    img = image.copy()
    h, w = img.shape[:2]
    n = int(primary_keep.size)
    gh, gw = grid_shape(n)
    overlay = img.copy()
    primary_prune = ~primary_keep.astype(bool)
    compare_prune = ~compare_keep.astype(bool)
    both_prune = primary_prune & compare_prune
    primary_only = primary_prune & ~compare_prune
    compare_only = compare_prune & ~primary_prune
    both_keep = ~primary_prune & ~compare_prune

    colors = {
        "both_prune": np.array([55, 55, 55], dtype=np.uint8),
        "primary_only": np.array([245, 42, 42], dtype=np.uint8),
        "compare_only": np.array([35, 105, 255], dtype=np.uint8),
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
        elif primary_only[idx]:
            color = colors["primary_only"]
        elif compare_only[idx]:
            color = colors["compare_only"]
        if color is not None:
            overlay[y0:y1, x0:x1] = (
                (1.0 - alpha) * overlay[y0:y1, x0:x1].astype(np.float32)
                + alpha * color.astype(np.float32)
            ).astype(np.uint8)
        elif draw_grid and both_keep[idx]:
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


def build_frame(rec, args, payload_cache: dict | None = None) -> np.ndarray:
    primary_scores = np.asarray(rec[args.primary_key], dtype=np.float32).reshape(-1)
    compare_scores = np.asarray(rec[args.compare_key], dtype=np.float32).reshape(-1)
    primary_keep = score_mask(primary_scores, args.keep_ratio)
    compare_keep = score_mask(compare_scores, args.keep_ratio)
    per = primary_scores.size // 2

    cams = [0, 1] if args.camera == "both" else [CAM_INDEX[args.camera]]
    panels = []
    for cam in cams:
        img = decode_record_image(rec, cam, payload_cache=payload_cache)
        lo, hi = cam * per, (cam + 1) * per
        panel = overlay_compare(
            img,
            primary_keep[lo:hi],
            compare_keep[lo:hi],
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
        primary_prune = ~primary_keep
        compare_prune = ~compare_keep
        both = int((primary_prune & compare_prune).sum())
        red = int((primary_prune & ~compare_prune).sum())
        blue = int((compare_prune & ~primary_prune).sum())
        lines = [
            f"ep={rec['episode_index']} step={rec['step_index']} keep={args.keep_ratio:.2f}",
            f"gray both prune={both} | red causal-only prune={red} | blue {args.compare_name}-only prune={blue}",
        ]
        frame = add_text(frame, lines)
    return frame


def safe(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)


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


def main():
    args = parse_args()
    if args.compare_name is None:
        args.compare_name = args.compare_key.replace("_scores", "").replace("_", "-")
    label_path = Path(args.label_dir) / f"gradient_labels_{args.suite}.pkl"
    records = pickle.load(open(label_path, "rb"))
    payload_cache = {"data_dir": args.data_dir}
    grouped = defaultdict(list)
    skipped = 0
    for rec in records:
        if args.primary_key not in rec or args.compare_key not in rec:
            skipped += 1
            continue
        compare = np.asarray(rec[args.compare_key], dtype=np.float32)
        if compare.size == 0 or float(np.abs(compare).sum()) <= 0:
            skipped += 1
            continue
        grouped[int(rec["episode_index"])].append(rec)
    episodes = args.episodes if args.episodes is not None else sorted(grouped)[: args.num_episodes]
    out = Path(args.output_dir)
    written = []
    for ep in episodes:
        if ep not in grouped:
            print(f"[WARN] missing usable episode {ep} for compare_key={args.compare_key}")
            continue
        name = (
            f"{args.suite}_ep{ep:04d}_keep{args.keep_ratio:.2f}_"
            f"causal_vs_{safe(args.compare_name)}_{args.camera}.mp4"
        )
        used = write_video(grouped[ep], args, out / name, payload_cache=payload_cache)
        written.append((out / name, used[0].get("instruction", ""), len(used)))
        print(out / name)

    cards = [
        "<html><body><h1>Pruning Mask Comparison</h1>",
        "<p>Gray: both prune. Red: causal prunes but comparison keeps. Blue: comparison prunes but causal keeps.</p>",
    ]
    if skipped:
        cards.append(f"<p>Skipped {skipped} records with missing/zero comparison scores.</p>")
    for path, instruction, nframes in written:
        cards.append(
            f"<h2>{html.escape(path.name)} ({nframes} frames)</h2>"
            f"<p>{html.escape(str(instruction))}</p>"
            f"<video src='{html.escape(path.name)}' controls loop muted width='512'></video>"
        )
    cards.append("</body></html>")
    (out / "index.html").write_text("\n".join(cards), encoding="utf-8")
    print(out / "index.html")


if __name__ == "__main__":
    main()
