#!/usr/bin/env python3
"""Render pruning-mask videos from saved OpenVLA-OFT gradient labels.

The video is label-driven: each frame corresponds to one saved sampled timestep
inside an RLDS episode.  It does not load the model or RLDS, so it is safe to run
while GPU jobs are active.
"""

from __future__ import annotations

import argparse
import html
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.masks import topk_mask


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", required=True)
    p.add_argument("--suite", default="libero_object")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--episodes", nargs="*", type=int, default=None)
    p.add_argument("--num_episodes", type=int, default=3)
    p.add_argument("--keep_ratio", type=float, default=None)
    p.add_argument("--prune_rate", type=float, default=0.7)
    p.add_argument("--score_key", default="causal_scores_log1p_sum_norm")
    p.add_argument("--fps", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.58)
    p.add_argument("--max_frames", type=int, default=None)
    return p.parse_args()


def decode_record_image(rec, cam: int) -> np.ndarray:
    if rec.get("images") is None:
        raise ValueError("This label file does not store images; regenerate labels with --image_storage jpg.")
    raw = rec["images"][cam]
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode saved JPEG image from label record.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def per_camera_mask(scores: np.ndarray, keep_ratio: float, num_cams: int = 2) -> np.ndarray:
    n = int(scores.size)
    per = n // num_cams
    cam_ids = np.repeat(np.arange(num_cams, dtype=np.int64), per)
    if cam_ids.size < n:
        cam_ids = np.pad(cam_ids, (0, n - cam_ids.size), constant_values=num_cams - 1)
    return topk_mask(scores, keep_ratio, cam_ids=cam_ids, per_camera=True)


def draw_token_overlay(
    image: np.ndarray,
    scores: np.ndarray,
    keep_mask: np.ndarray,
    alpha: float,
) -> np.ndarray:
    img = image.copy()
    h, w = img.shape[:2]
    n = int(scores.size)
    gh = int(round(np.sqrt(n)))
    gw = int(np.ceil(n / max(1, gh)))
    if gh * gw < n:
        gh += 1
    overlay = img.copy()
    kept = keep_mask.astype(bool)
    s = np.asarray(scores, dtype=np.float32)
    s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    if float(s.max()) > float(s.min()):
        sn = (s - s.min()) / (s.max() - s.min() + 1e-12)
    else:
        sn = np.zeros_like(s)

    for idx in range(n):
        y = idx // gw
        x = idx % gw
        x0 = int(round(x * w / gw))
        x1 = int(round((x + 1) * w / gw))
        y0 = int(round(y * h / gh))
        y1 = int(round((y + 1) * h / gh))
        if not kept[idx]:
            # Red/orange occlusion for pruned tokens; intensity tracks teacher score.
            color = np.array([255, 45 + int(100 * sn[idx]), 35], dtype=np.uint8)
            overlay[y0:y1, x0:x1] = (
                0.55 * overlay[y0:y1, x0:x1].astype(np.float32) + 0.45 * color.astype(np.float32)
            ).astype(np.uint8)
        else:
            cv2.rectangle(overlay, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), (40, 220, 80), 1)
    out = (alpha * overlay.astype(np.float32) + (1.0 - alpha) * img.astype(np.float32)).astype(np.uint8)
    return out


def add_text_bar(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    h, w = frame.shape[:2]
    bar_h = 58 + 22 * max(0, len(lines) - 1)
    canvas = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas[:h] = frame
    canvas[h:] = 245
    y = h + 24
    for line in lines:
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
        y += 22
    return canvas


def make_frame(rec, keep_ratio: float, score_key: str, alpha: float) -> np.ndarray:
    scores = np.asarray(rec[score_key], dtype=np.float32).reshape(-1)
    keep = per_camera_mask(scores, keep_ratio, num_cams=2)
    per = scores.size // 2
    panels = []
    for cam, name in enumerate(["agentview", "wrist"]):
        img = decode_record_image(rec, cam)
        cam_scores = scores[cam * per : (cam + 1) * per]
        cam_keep = keep[cam * per : (cam + 1) * per]
        masked = draw_token_overlay(img, cam_scores, cam_keep, alpha)
        original = img.copy()
        cv2.putText(original, f"{name} original", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(masked, f"{name} pruned mask", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        panels.append(np.concatenate([original, masked], axis=1))
    frame = np.concatenate(panels, axis=0)
    kept = int(keep.sum())
    total = int(keep.size)
    lines = [
        f"{rec['suite']} ep={rec['episode_index']} step={rec['step_index']} keep={keep_ratio:.2f} kept={kept}/{total}",
        f"instruction: {str(rec.get('instruction', rec.get('language_instruction', '')) )[:110]}",
    ]
    return add_text_bar(frame, lines)


def safe_name(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)


def write_video(records, output_path: Path, keep_ratio: float, score_key: str, fps: int, alpha: float, max_frames: int | None):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: (int(r.get("step_index", 0)), int(r.get("sample_rank_in_episode", 0))))
    if max_frames is not None:
        ordered = ordered[:max_frames]
    frames = [make_frame(r, keep_ratio, score_key, alpha) for r in ordered]
    if not frames:
        return None
    writer = imageio.get_writer(output_path, fps=fps, codec="libx264", quality=8)
    try:
        for fr in frames:
            writer.append_data(fr)
    finally:
        writer.close()
    return {
        "path": output_path,
        "num_frames": len(frames),
        "instruction": ordered[0].get("instruction", ordered[0].get("language_instruction", "")),
        "episode_index": int(ordered[0]["episode_index"]),
    }


def main():
    args = parse_args()
    keep_ratio = float(args.keep_ratio) if args.keep_ratio is not None else 1.0 - float(args.prune_rate)
    label_path = Path(args.label_dir) / f"gradient_labels_{args.suite}.pkl"
    records = pickle.load(open(label_path, "rb"))
    grouped = defaultdict(list)
    for rec in records:
        if args.score_key not in rec:
            continue
        grouped[int(rec["episode_index"])].append(rec)

    episode_ids = args.episodes
    if episode_ids is None:
        episode_ids = sorted(grouped)[: args.num_episodes]

    out = Path(args.output_dir)
    written = []
    for ep in episode_ids:
        if ep not in grouped:
            print(f"[WARN] missing episode {ep} in {label_path}")
            continue
        name = f"{args.suite}_ep{ep:04d}_keep{keep_ratio:.2f}_{safe_name(args.score_key)}.mp4"
        item = write_video(grouped[ep], out / name, keep_ratio, args.score_key, args.fps, args.alpha, args.max_frames)
        if item:
            written.append(item)
            print(item["path"])

    cards = []
    for item in written:
        rel = item["path"].name
        cards.append(
            "<section>"
            f"<h2>{html.escape(args.suite)} episode {item['episode_index']} | keep={keep_ratio:.2f}</h2>"
            f"<p>{html.escape(str(item['instruction']))}</p>"
            f"<video src='{html.escape(rel)}' controls loop muted width='960'></video>"
            "</section>"
        )
    index = out / "index.html"
    index.write_text(
        "<html><body><h1>OpenVLA-OFT Pruned Token Rollout Visualization</h1>"
        "<p>Red/orange cells are pruned visual tokens. Green grid cells are kept tokens.</p>"
        + "\n".join(cards)
        + "</body></html>",
        encoding="utf-8",
    )
    print(index)


if __name__ == "__main__":
    main()
