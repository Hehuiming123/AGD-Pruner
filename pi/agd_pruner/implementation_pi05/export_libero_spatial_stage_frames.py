#!/usr/bin/env python3
"""Export a few stage frames from one LIBERO-Spatial RLDS demonstration."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OPENVLA_OFT = ROOT / "openvla-oft"
if str(OPENVLA_OFT) not in sys.path:
    sys.path.insert(0, str(OPENVLA_OFT))

from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes  # noqa: E402


def title_case_instruction(text: str) -> str:
    words = re.sub(r"\s+", " ", text.strip()).split(" ")
    return " ".join(w[:1].upper() + w[1:] for w in words if w)


def safe_filename(text: str) -> str:
    text = title_case_instruction(text)
    text = "".join(ch if ch.isalnum() or ch in " -_" else "" for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def resize_pad(image: np.ndarray, size: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(size / float(h), size / float(w))
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def save_rgb(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/modified_libero_rlds")
    parser.add_argument("--output_dir", default=str(ROOT / "outputs/libero_spatial_stage_frames"))
    parser.add_argument("--episode_index", type=int, default=-1, help="Use -1 to sample from the first --sample_pool episodes.")
    parser.add_argument("--sample_pool", type=int, default=80)
    parser.add_argument("--num_frames", type=int, default=5)
    parser.add_argument("--resize", type=int, default=224)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    _, _, dataset = iter_rlds_episodes(args.data_dir, "libero_spatial")
    target_episode = int(args.episode_index)
    if target_episode < 0:
        rng = np.random.default_rng(int(args.seed))
        target_episode = int(rng.integers(0, max(1, int(args.sample_pool))))

    chosen_steps = None
    for ep_idx, episode in enumerate(dataset):
        if ep_idx == target_episode:
            chosen_steps = list(episode["steps"])
            break
    if chosen_steps is None:
        raise RuntimeError(f"Could not find libero_spatial episode {target_episode}")
    if len(chosen_steps) < 2:
        raise RuntimeError(f"Episode {args.episode_index} is too short: {len(chosen_steps)}")

    first_payload = extract_step_payload(chosen_steps[0])
    if first_payload is None:
        raise RuntimeError("Failed to decode the first step")
    instruction = str(first_payload["instruction"])
    prefix = safe_filename(instruction)

    frame_ids = np.linspace(0, len(chosen_steps) - 1, int(args.num_frames)).round().astype(int).tolist()
    manifest = {
        "suite": "libero_spatial",
        "episode_index": int(target_episode),
        "instruction": instruction,
        "num_steps": int(len(chosen_steps)),
        "frame_ids": frame_ids,
        "files": [],
    }

    for step_id in frame_ids:
        payload = extract_step_payload(chosen_steps[int(step_id)])
        if payload is None:
            continue
        agent = resize_pad(np.asarray(payload["images"][0], dtype=np.uint8), int(args.resize))
        wrist = resize_pad(np.asarray(payload["images"][1], dtype=np.uint8), int(args.resize))
        combo = np.concatenate([agent, wrist], axis=1)

        base = f"{prefix} Frame {int(step_id):04d}"
        paths = {
            "agentview": out / f"{base} Agentview.png",
            "wrist": out / f"{base} Wrist.png",
            "combined": out / f"{base}.png",
        }
        save_rgb(paths["agentview"], agent)
        save_rgb(paths["wrist"], wrist)
        save_rgb(paths["combined"], combo)
        manifest["files"].append({k: str(v) for k, v in paths.items()} | {"frame": int(step_id)})

    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
