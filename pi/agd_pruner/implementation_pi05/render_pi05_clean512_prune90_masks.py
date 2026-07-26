#!/usr/bin/env python3
"""Render PI0.5 clean512 V3Mix prune-90 mask previews."""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "openvla-oft"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", required=True)
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--num_samples", type=int, default=4)
    p.add_argument("--prune_rate", type=float, default=0.9)
    p.add_argument("--mask_dir", default="")
    return p.parse_args()


def sanitize(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9 ]+", " ", str(text)).strip()
    text = re.sub(r"\s+", " ", text)
    return text.title() or "Instruction"


def per_view_keep(scores: np.ndarray, prune_rate: float, view_len: int = 256) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if scores.size != 512:
        raise ValueError(f"expected clean512 scores, got {scores.shape}")
    keep = np.zeros_like(scores, dtype=bool)
    k = max(1, int(round(view_len * (1.0 - float(prune_rate)))))
    for start in (0, view_len):
        end = start + view_len
        local = scores[start:end]
        chosen = np.argpartition(-local, k - 1)[:k]
        keep[start + chosen] = True
    return keep


def overlay(image: np.ndarray, keep_256: np.ndarray, alpha: int = 170) -> Image.Image:
    img = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    w, h = img.size
    keep = np.asarray(keep_256, dtype=bool).reshape(16, 16)
    mask = Image.fromarray((~keep).astype(np.uint8) * alpha, mode="L").resize((w, h), Image.Resampling.NEAREST)
    dark = Image.new("RGBA", (w, h), (0, 0, 0, alpha))
    base = img.convert("RGBA")
    base.alpha_composite(Image.composite(dark, Image.new("RGBA", (w, h), (0, 0, 0, 0)), mask))
    return base.convert("RGB")


def side_by_side(image: np.ndarray, keep_256: np.ndarray) -> Image.Image:
    left = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    right = overlay(image, keep_256)
    w, h = left.size
    sep = 5
    canvas = Image.new("RGB", (w * 2 + sep, h), (255, 255, 255))
    canvas.paste(left, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([w, 0, w + sep - 1, h], fill=(180, 0, 0))
    canvas.paste(right, (w + sep, 0))
    return canvas


def load_rows(output_dir: Path, n: int) -> list[dict]:
    rows = pickle.load((output_dir / "labels_v3mix" / "gradient_labels_all.pkl").open("rb"))
    rows = sorted(rows, key=lambda r: int(r["dataset_index"]))
    return rows[:n]


def fetch_payloads(data_dir: str, rows: list[dict]) -> dict[int, dict]:
    wanted = {(str(r["suite"]), int(r["episode_index"]), int(r["step_index"])): int(r["dataset_index"]) for r in rows}
    out: dict[int, dict] = {}
    suites = sorted({k[0] for k in wanted})
    for suite in suites:
        _, _, dataset = iter_rlds_episodes(data_dir, suite)
        max_ep = max(ep for s, ep, _ in wanted if s == suite)
        for episode_index, episode in enumerate(dataset):
            if episode_index > max_ep:
                break
            step_indices = {step for s, ep, step in wanted if s == suite and ep == episode_index}
            if not step_indices:
                continue
            steps = list(episode["steps"])
            for step_index in step_indices:
                payload = extract_step_payload(steps[int(step_index)])
                if payload is None:
                    raise RuntimeError(f"missing payload for {suite} ep={episode_index} step={step_index}")
                out[wanted[(suite, episode_index, step_index)]] = payload
            if len(out) == len(rows):
                return out
    return out


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    mask_dir = Path(args.mask_dir) if args.mask_dir else output_dir / "mask_previews_prune90"
    mask_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(output_dir, int(args.num_samples))
    payloads = fetch_payloads(args.data_dir, rows)

    written = []
    for row in rows:
        dataset_index = int(row["dataset_index"])
        payload = payloads[dataset_index]
        scores = np.asarray(row["causal_scores_raw"], dtype=np.float32)
        keep = per_view_keep(scores, float(args.prune_rate))
        instruction = sanitize(row.get("instruction", "Instruction"))
        step = int(row["step_index"])
        images = [np.asarray(payload["images"][0]), np.asarray(payload["images"][1])]
        view_names = ["Global", "Wrist"]
        panels = [side_by_side(img, keep[i * 256 : (i + 1) * 256]) for i, img in enumerate(images)]
        width = max(p.width for p in panels)
        height = sum(p.height for p in panels) + 8
        canvas = Image.new("RGB", (width, height), (255, 255, 255))
        y = 0
        for panel in panels:
            canvas.paste(panel, (0, y))
            y += panel.height + 8
        path = mask_dir / f"{instruction} Frame {step} Prune90.png"
        canvas.save(path)
        written.append(str(path))

    summary = {"output_dir": str(output_dir), "mask_dir": str(mask_dir), "num_images": len(written), "files": written}
    (mask_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
