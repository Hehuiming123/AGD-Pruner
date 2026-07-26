#!/usr/bin/env python3
"""Render PI0.5 causal-label pruning-mask rollout videos.

The videos follow the OpenVLA-OFT mask visualization style: each frame shows
agentview/wrist observations and the masks induced by the same label scores at
several pruning ratios.  Dark gray means the token is pruned; visible image
content means the token is kept.  The padded third PI0.5 image slot is ignored.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OPENVLA_OFT = ROOT / "openvla-oft"
if str(OPENVLA_OFT) not in sys.path:
    sys.path.insert(0, str(OPENVLA_OFT))

from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes  # noqa: E402


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
VIEW_NAMES = ("agentview", "wrist")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--label_dir",
        default="../outputs/pi05_pruning/preonline_rlds33860_true_fm_20260620_0615/labels_v3mix",
    )
    parser.add_argument("--data_dir", default="data/modified_libero_rlds")
    parser.add_argument("--output_dir", default="../outputs/pi05_pruning/visualizations/mask_rollouts_20260627")
    parser.add_argument("--suites", nargs="+", default=list(SUITES))
    parser.add_argument("--prune_rates", default="0.30,0.50,0.70,0.90")
    parser.add_argument("--score_key", default="causal_scores_log1p_sum_norm")
    parser.add_argument("--num_episodes", type=int, default=1)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument("--alpha", type=float, default=0.72)
    parser.add_argument("--draw_grid", action="store_true")
    parser.add_argument("--min_frames", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def parse_rates(value: str) -> list[float]:
    rates = [float(item) for item in value.replace(",", " ").split() if item.strip()]
    if not rates or any(rate < 0.0 or rate >= 1.0 for rate in rates):
        raise ValueError("--prune_rates must contain pruning fractions in [0, 1)")
    return rates


def safe_name(text: str, limit: int = 80) -> str:
    text = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in text.strip())
    return (text[:limit] or "sample").strip("_")


def load_labels(label_dir: Path, suite: str) -> list[dict]:
    path = label_dir / f"gradient_labels_{suite}.pkl"
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("rb") as handle:
        rows = pickle.load(handle)
    return list(rows)


def group_episodes(records: list[dict], score_key: str, min_frames: int) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for rec in records:
        if score_key not in rec:
            continue
        scores = np.asarray(rec[score_key], dtype=np.float32).reshape(-1)
        valid = np.asarray(rec.get("visual_valid_mask", np.ones_like(scores, dtype=bool)), dtype=bool).reshape(-1)
        if scores.size == 0 or valid.size != scores.size or int(valid.sum()) <= 0:
            continue
        grouped[int(rec["episode_index"])].append(rec)
    return {ep: sorted(rows, key=lambda r: (int(r["step_index"]), int(r.get("sample_rank_in_episode", 0)))) for ep, rows in grouped.items() if len(rows) >= min_frames}


def load_episode_steps(data_dir: str, suite: str, episode_index: int):
    _, _, dataset = iter_rlds_episodes(data_dir, suite)
    for idx, episode in enumerate(dataset):
        if idx == int(episode_index):
            return list(episode["steps"])
    raise IndexError(f"{suite}: episode {episode_index} not found")


def get_images(steps, step_index: int) -> tuple[np.ndarray, np.ndarray]:
    payload = extract_step_payload(steps[int(step_index)])
    if payload is None:
        raise RuntimeError(f"Failed to decode RLDS step {step_index}")
    return np.asarray(payload["images"][0], dtype=np.uint8), np.asarray(payload["images"][1], dtype=np.uint8)


def view_slices(view_lengths: list[int]) -> list[slice]:
    offsets = np.cumsum([0] + [int(v) for v in view_lengths])
    return [slice(int(offsets[i]), int(offsets[i + 1])) for i in range(len(view_lengths))]


def per_view_keep_mask(scores: np.ndarray, valid: np.ndarray, view_lengths: list[int], prune_rate: float) -> np.ndarray:
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    keep = np.zeros(scores.size, dtype=bool)
    for sl in view_slices(view_lengths):
        idx = np.arange(sl.start, sl.stop)
        idx = idx[valid[idx]]
        if idx.size == 0:
            continue
        k = max(1, min(int(idx.size), int(round(idx.size * (1.0 - float(prune_rate))))))
        chosen = idx[np.argsort(-scores[idx], kind="stable")[:k]]
        keep[chosen] = True
    return keep


def grid_shape(n_tokens: int) -> tuple[int, int]:
    side = int(round(np.sqrt(max(1, n_tokens))))
    if side * side == n_tokens:
        return side, side
    h = side
    w = int(np.ceil(n_tokens / max(1, h)))
    return h, w


def overlay_pruned(image: np.ndarray, keep: np.ndarray, valid: np.ndarray, *, alpha: float, draw_grid: bool) -> np.ndarray:
    img = np.asarray(image, dtype=np.uint8).copy()
    h, w = img.shape[:2]
    keep = np.asarray(keep, dtype=bool).reshape(-1)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    gh, gw = grid_shape(keep.size)
    overlay = img.copy()
    gray = np.array([42, 42, 42], dtype=np.float32)
    green = (30, 210, 80)
    for idx in range(keep.size):
        y = idx // gw
        x = idx % gw
        y0 = int(round(y * h / gh))
        y1 = int(round((y + 1) * h / gh))
        x0 = int(round(x * w / gw))
        x1 = int(round((x + 1) * w / gw))
        if not valid[idx] or not keep[idx]:
            patch = overlay[y0:y1, x0:x1].astype(np.float32)
            overlay[y0:y1, x0:x1] = ((1.0 - alpha) * patch + alpha * gray).astype(np.uint8)
        elif draw_grid:
            cv2.rectangle(overlay, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), green, 1)
    return overlay


def label_panel(frame: np.ndarray, title: str) -> np.ndarray:
    h, w = frame.shape[:2]
    bar = np.full((30, w, 3), 248, dtype=np.uint8)
    out = np.concatenate([bar, frame], axis=0)
    cv2.putText(out, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 20), 1, cv2.LINE_AA)
    return out


def header(width: int, lines: list[str]) -> np.ndarray:
    height = 26 + 22 * len(lines)
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    y = 28
    for i, line in enumerate(lines):
        scale = 0.62 if i == 0 else 0.50
        thick = 2 if i == 0 else 1
        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (10, 10, 10), thick, cv2.LINE_AA)
        y += 22
    return canvas


def build_frame(rec: dict, steps, prune_rates: list[float], args: argparse.Namespace) -> np.ndarray:
    agent, wrist = get_images(steps, int(rec["step_index"]))
    scores = np.asarray(rec[args.score_key], dtype=np.float32).reshape(-1)
    valid = np.asarray(rec.get("visual_valid_mask", np.ones_like(scores, dtype=bool)), dtype=bool).reshape(-1)
    view_lengths = [int(x) for x in rec.get("view_lengths", [256, 256, 256])]
    slices = view_slices(view_lengths)

    rows = []
    for view_id, (view_name, image) in enumerate(zip(VIEW_NAMES, (agent, wrist))):
        panels = [label_panel(image, f"{view_name} | original")]
        for rate in prune_rates:
            keep = per_view_keep_mask(scores, valid, view_lengths, rate)
            sl = slices[view_id]
            masked = overlay_pruned(
                image,
                keep[sl],
                valid[sl],
                alpha=float(args.alpha),
                draw_grid=bool(args.draw_grid),
            )
            kept = int(keep[sl].sum())
            total = int(valid[sl].sum())
            panels.append(label_panel(masked, f"Prune {int(round(rate * 100))}% | keep {kept}/{total}"))
        rows.append(np.concatenate(panels, axis=1))

    body = np.concatenate(rows, axis=0)
    instr = str(rec.get("instruction", rec.get("language_instruction", "")))
    meta = (
        f"{rec.get('suite')} | ep {int(rec['episode_index'])} | step {int(rec['step_index'])} "
        f"| label={rec.get('label_version', 'unknown')}"
    )
    note = "Dark gray = pruned visual tokens; third PI0.5 padding image slot is masked and not shown."
    return np.concatenate([header(body.shape[1], [meta, f"Instruction: {instr}", note]), body], axis=0)


def write_video(records: list[dict], args: argparse.Namespace, out_path: Path) -> list[dict]:
    records = records[: int(args.max_frames)]
    steps = load_episode_steps(args.data_dir, str(records[0]["suite"]), int(records[0]["episode_index"]))
    prune_rates = parse_rates(args.prune_rates)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out_path, fps=int(args.fps), codec="libx264", quality=8, macro_block_size=1)
    try:
        for rec in records:
            writer.append_data(build_frame(rec, steps, prune_rates, args))
    finally:
        writer.close()
    return records


def write_html(index_rows: list[dict], out_dir: Path) -> None:
    lines = [
        "<!doctype html><meta charset='utf-8'><title>PI0.5 pruning mask rollouts</title>",
        "<style>body{font-family:Arial,sans-serif;margin:24px} video{max-width:100%;border:1px solid #ddd} .item{margin:24px 0}</style>",
        "<h1>PI0.5 causal-label pruning mask rollout videos</h1>",
    ]
    for row in index_rows:
        rel = html.escape(row["path"])
        lines.append("<div class='item'>")
        lines.append(f"<h3>{html.escape(row['suite'])} | ep {row['episode']} | {html.escape(row['instruction'])}</h3>")
        lines.append(f"<p>frames={row['frames']} | score={html.escape(row['score_key'])} | prune rates={html.escape(row['prune_rates'])}</p>")
        lines.append(f"<video src='{rel}' controls loop muted></video>")
        lines.append("</div>")
    (out_dir / "index.html").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_rows = []
    manifest = {
        "schema_version": "pi05_label_pruning_mask_rollout_v1",
        "label_dir": str(args.label_dir),
        "score_key": args.score_key,
        "prune_rates": parse_rates(args.prune_rates),
        "suites": args.suites,
        "videos": [],
    }
    for suite in args.suites:
        records = load_labels(Path(args.label_dir), suite)
        grouped = group_episodes(records, args.score_key, int(args.min_frames))
        chosen_eps = sorted(grouped)[: int(args.num_episodes)]
        for ep in chosen_eps:
            rows = grouped[ep]
            instr = str(rows[0].get("instruction", rows[0].get("language_instruction", "")))
            name = f"{suite}_ep{ep:04d}_{safe_name(instr, 60)}_mask_rollout.mp4"
            out_path = out_dir / suite / name
            if out_path.exists() and not args.force:
                used = rows[: int(args.max_frames)]
            else:
                used = write_video(rows, args, out_path)
            rel = str(out_path.relative_to(out_dir))
            row = {
                "suite": suite,
                "episode": int(ep),
                "instruction": instr,
                "frames": len(used),
                "path": rel,
                "score_key": args.score_key,
                "prune_rates": args.prune_rates,
            }
            index_rows.append(row)
            manifest["videos"].append(row)
            print(f"[video] {out_path} frames={len(used)}", flush=True)
    write_html(index_rows, out_dir)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] {out_dir}")
    print(f"[done] {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
