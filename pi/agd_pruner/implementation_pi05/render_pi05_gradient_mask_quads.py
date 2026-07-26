#!/usr/bin/env python3
"""Render PI0.5 gradient-label pruning masks as 2x2 view quads.

Layout:
  top-left:  global/agent view original
  top-right: wrist view original
  bottom-left:  global/agent view with dark mask
  bottom-right: wrist view with dark mask
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "openvla-oft"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes  # noqa: E402


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--label_dir",
        default="../outputs/pi05_pruning/uniform20_final_action_kv_20260710_163553/labels_v1",
    )
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--output_dir", default="../outputs/pi05_pruning/gradient_mask_quads_20260720")
    p.add_argument("--prune_rate", type=float, default=0.9)
    p.add_argument("--num_per_suite", type=int, default=2)
    p.add_argument("--alpha", type=int, default=178)
    p.add_argument("--red_width", type=int, default=5)
    p.add_argument("--selection", choices=("first", "mid", "concentrated_mid"), default="concentrated_mid")
    p.add_argument("--budget_mode", choices=("per_view", "global512"), default="global512")
    p.add_argument("--min_step_frac", type=float, default=0.25)
    p.add_argument("--max_step_frac", type=float, default=0.85)
    return p.parse_args()


def sanitize(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9 ]+", " ", str(text)).strip()
    text = re.sub(r"\s+", " ", text)
    return text.title() or "Instruction"


def step_fraction(row: dict) -> float:
    steps = max(1, int(row.get("episode_num_steps", 1)) - 1)
    return float(int(row.get("step_index", 0))) / float(steps)


def score_concentration(row: dict, keep_frac: float = 0.10) -> float:
    scores = np.asarray(row["causal_scores_raw"], dtype=np.float32).reshape(-1)
    valid = np.asarray(row.get("visual_valid_mask", np.isfinite(scores)), dtype=bool).reshape(-1)
    scores = scores[:512]
    valid = valid[:512]
    good = valid & np.isfinite(scores)
    if int(good.sum()) == 0:
        return -1.0
    vals = np.maximum(scores[good], 0.0)
    total = float(vals.sum())
    if total <= 0.0:
        return -1.0
    k = max(1, int(round(float(keep_frac) * vals.size)))
    top = np.partition(vals, vals.size - k)[-k:]
    return float(top.sum() / total)


def load_rows(
    label_dir: Path,
    num_per_suite: int,
    *,
    selection: str,
    min_step_frac: float,
    max_step_frac: float,
) -> list[dict]:
    rows = pickle.load((label_dir / "gradient_labels_all.pkl").open("rb"))
    rows = sorted(rows, key=lambda r: (str(r.get("suite", "")), int(r.get("episode_index", 0)), int(r.get("step_index", 0))))
    candidates: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        suite = str(row.get("suite", ""))
        if suite not in SUITES:
            continue
        scores = np.asarray(row["causal_scores_raw"], dtype=np.float32).reshape(-1)
        valid = np.asarray(row.get("visual_valid_mask", np.isfinite(scores)), dtype=bool).reshape(-1)
        if scores.size >= 512 and int(valid[:512].sum()) == 512:
            if selection == "first" or min_step_frac <= step_fraction(row) <= max_step_frac:
                candidates[suite].append(row)

    selected: list[dict] = []
    for suite in SUITES:
        suite_rows = candidates.get(suite, [])
        if selection == "concentrated_mid":
            suite_rows = sorted(
                suite_rows,
                key=lambda r: (-score_concentration(r), abs(step_fraction(r) - 0.55), int(r.get("episode_index", 0))),
            )
        elif selection == "mid":
            suite_rows = sorted(suite_rows, key=lambda r: (abs(step_fraction(r) - 0.55), int(r.get("episode_index", 0))))
        selected.extend(suite_rows[:num_per_suite])
    return selected


def fetch_payloads(data_dir: str, rows: list[dict]) -> dict[int, dict]:
    wanted = {(str(r["suite"]), int(r["episode_index"]), int(r["step_index"])): int(r["dataset_index"]) for r in rows}
    out: dict[int, dict] = {}
    for suite in sorted({k[0] for k in wanted}):
        _, _, dataset = iter_rlds_episodes(data_dir, suite)
        max_ep = max(ep for s, ep, _ in wanted if s == suite)
        for episode_index, episode in enumerate(dataset):
            if episode_index > max_ep:
                break
            step_indices = {step for s, ep, step in wanted if s == suite and ep == episode_index}
            if not step_indices:
                continue
            steps = list(episode["steps"])
            for step_index in sorted(step_indices):
                payload = extract_step_payload(steps[int(step_index)])
                if payload is None:
                    raise RuntimeError(f"missing payload for {suite} ep={episode_index} step={step_index}")
                out[wanted[(suite, episode_index, step_index)]] = payload
    missing = {int(r["dataset_index"]) for r in rows} - set(out)
    if missing:
        raise RuntimeError(f"missing payloads for dataset_index={sorted(missing)[:5]}")
    return out


def keep_from_scores(scores: np.ndarray, valid: np.ndarray, prune_rate: float, view_len: int = 256, budget_mode: str = "global512") -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    if scores.size < 2 * view_len:
        raise ValueError(f"expected at least two 256-token views, got {scores.size}")
    keep = np.zeros(2 * view_len, dtype=bool)
    if budget_mode == "global512":
        valid_idx = np.where(valid[: 2 * view_len] & np.isfinite(scores[: 2 * view_len]))[0]
        k = max(1, int(round((2 * view_len) * (1.0 - float(prune_rate)))))
        kk = min(k, valid_idx.size)
        chosen = valid_idx[np.argpartition(-scores[valid_idx], kk - 1)[:kk]]
        keep[chosen] = True
        return keep

    k = max(1, int(round(view_len * (1.0 - float(prune_rate)))))
    for view_id in range(2):
        start = view_id * view_len
        end = start + view_len
        local_scores = scores[start:end]
        local_valid = valid[start:end]
        valid_idx = np.where(local_valid & np.isfinite(local_scores))[0]
        if valid_idx.size == 0:
            continue
        kk = min(k, valid_idx.size)
        chosen_local = valid_idx[np.argpartition(-local_scores[valid_idx], kk - 1)[:kk]]
        keep[start + chosen_local] = True
    return keep


def masked_view(image: np.ndarray, keep_256: np.ndarray, alpha: int) -> Image.Image:
    img = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    w, h = img.size
    keep = np.asarray(keep_256, dtype=bool).reshape(16, 16)
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    dark = (25, 25, 25, int(alpha))
    for idx in range(256):
        r, c = divmod(idx, 16)
        x0 = int(round(c * w / 16))
        x1 = int(round((c + 1) * w / 16))
        y0 = int(round(r * h / 16))
        y1 = int(round((r + 1) * h / 16))
        if not bool(keep[r, c]):
            draw.rectangle((x0, y0, max(x0, x1), max(y0, y1)), fill=dark)
    base = Image.alpha_composite(base, overlay)
    return base.convert("RGB")


def render_quad(global_img: np.ndarray, wrist_img: np.ndarray, keep: np.ndarray, alpha: int, red_width: int) -> Image.Image:
    left_top = Image.fromarray(np.asarray(global_img, dtype=np.uint8)).convert("RGB")
    right_top = Image.fromarray(np.asarray(wrist_img, dtype=np.uint8)).convert("RGB")
    left_bottom = masked_view(global_img, keep[:256], alpha)
    right_bottom = masked_view(wrist_img, keep[256:512], alpha)
    w, h = left_top.size
    right_top = right_top.resize((w, h), Image.Resampling.BILINEAR)
    right_bottom = right_bottom.resize((w, h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (2 * w + red_width, 2 * h + red_width), (255, 255, 255))
    canvas.paste(left_top, (0, 0))
    canvas.paste(right_top, (w + red_width, 0))
    canvas.paste(left_bottom, (0, h + red_width))
    canvas.paste(right_bottom, (w + red_width, h + red_width))
    draw = ImageDraw.Draw(canvas)
    red = (180, 34, 34)
    draw.rectangle([w, 0, w + red_width - 1, 2 * h + red_width], fill=red)
    draw.rectangle([0, h, 2 * w + red_width, h + red_width - 1], fill=red)
    return canvas


def main() -> None:
    args = parse_args()
    label_dir = Path(args.label_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(
        label_dir,
        int(args.num_per_suite),
        selection=str(args.selection),
        min_step_frac=float(args.min_step_frac),
        max_step_frac=float(args.max_step_frac),
    )
    payloads = fetch_payloads(args.data_dir, rows)
    written = []
    for row in rows:
        payload = payloads[int(row["dataset_index"])]
        scores = np.asarray(row["causal_scores_raw"], dtype=np.float32)
        valid = np.asarray(row.get("visual_valid_mask", np.isfinite(scores)), dtype=bool)
        keep = keep_from_scores(scores, valid, float(args.prune_rate), budget_mode=str(args.budget_mode))
        images = payload["images"]
        quad = render_quad(np.asarray(images[0]), np.asarray(images[1]), keep, int(args.alpha), int(args.red_width))
        name = (
            f"{sanitize(row.get('instruction', 'Instruction'))} "
            f"{row['suite']} Ep{int(row['episode_index']):04d} Frame {int(row['step_index']):04d} "
            f"Prune{int(round(float(args.prune_rate) * 100))}.png"
        )
        path = out_dir / name
        quad.save(path)
        written.append(
            {
                "file": str(path),
                "suite": str(row["suite"]),
                "episode_index": int(row["episode_index"]),
                "step_index": int(row["step_index"]),
                "instruction": str(row.get("instruction", "")),
                "num_scores": int(scores.size),
                "valid_tokens_first_two_views": int(valid[:512].sum()),
                "kept_tokens": int(keep.sum()),
                "budget_mode": str(args.budget_mode),
                "step_fraction": float(step_fraction(row)),
                "score_concentration": float(score_concentration(row)),
            }
        )
    summary = {
        "label_dir": str(label_dir),
        "output_dir": str(out_dir),
        "prune_rate": float(args.prune_rate),
        "selection": str(args.selection),
        "budget_mode": str(args.budget_mode),
        "min_step_frac": float(args.min_step_frac),
        "max_step_frac": float(args.max_step_frac),
        "num_images": len(written),
        "files": written,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
