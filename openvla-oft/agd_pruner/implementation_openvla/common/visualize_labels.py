#!/usr/bin/env python3
"""Render simple HTML/PNG visualizations of OpenVLA-OFT causal labels."""

from __future__ import annotations

import argparse
import base64
import io
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", required=True)
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_examples", type=int, default=64)
    return p.parse_args()


def b64fig(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def payload_for(data_dir, suite, episode_index, step_index, cache):
    key = (suite, int(episode_index))
    if key not in cache:
        _, _, ds = iter_rlds_episodes(data_dir, suite)
        for i, ep in enumerate(ds):
            if i == int(episode_index):
                cache[key] = list(ep["steps"])
                break
    return extract_step_payload(cache[key][int(step_index)])


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = pickle.load(open(Path(args.label_dir) / f"gradient_labels_{args.suite}.pkl", "rb"))[: args.num_examples]
    cache = {}
    cards = []
    for i, rec in enumerate(records):
        payload = payload_for(args.data_dir, args.suite, rec["episode_index"], rec["step_index"], cache)
        scores = np.asarray(rec["causal_scores_log1p_sum_norm"], dtype=np.float32)
        per_cam = scores.size // 2
        fig, axes = plt.subplots(2, 2, figsize=(6, 5))
        for cam in range(2):
            img = payload["images"][cam]
            s = scores[cam * per_cam : (cam + 1) * per_cam]
            h = int(round(np.sqrt(s.size)))
            w = int(np.ceil(s.size / h))
            heat = np.zeros((h * w,), dtype=np.float32)
            heat[: s.size] = s
            heat = heat.reshape(h, w)
            axes[cam, 0].imshow(img)
            axes[cam, 0].axis("off")
            axes[cam, 1].imshow(img)
            axes[cam, 1].imshow(heat, cmap="magma", alpha=0.55, extent=(0, img.shape[1], img.shape[0], 0))
            axes[cam, 1].axis("off")
        fig.suptitle(f"{args.suite} ep={rec['episode_index']} step={rec['step_index']}")
        cards.append(f"<h3>#{i}: {rec['instruction']}</h3><img src='data:image/png;base64,{b64fig(fig)}'>")
    html = "<html><body><h1>OpenVLA-OFT Causal Label Visualization</h1>" + "\n".join(cards) + "</body></html>"
    (out / "index.html").write_text(html, encoding="utf-8")
    print(out / "index.html")


if __name__ == "__main__":
    main()
