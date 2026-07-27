#!/usr/bin/env python3
"""Visualize redundancy in single-score causal Top-K token selection.

This script is an offline diagnostic inspired by the sparsity-pattern figures
in Sparse ActionGen.  It uses the cached OpenVLA-OFT visual-token features and
gradient-sensitivity fused labels, so it does not run LIBERO or the full VLA.

The core question is:

    Does single-token causal Top-K repeatedly keep highly similar tokens, and
    can a fixed-budget redundancy-aware replacement keep a more diverse subset?

For each state, we compare:

* causal_topk: V1-new Gate/teacher-style per-camera causal Top-K;
* causal_mmr: same per-camera budget, but selected from causal candidates with
  MMR-style feature de-duplication.

The output includes:

* CSV/Markdown aggregate metrics;
* per-frame contact-sheet PNGs;
* MP4 sequences showing how redundancy and replacement patterns change across
  sampled rollout frames.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-openvla-causal-redundancy")

import cv2
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.complementary_selector import redundancy_select_indices
from causal_pruning.common.masks import grid_shape, topk_mask


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", default="outputs/causal_pruning_v1_self_action_feature_cache_full")
    p.add_argument("--output_dir", default="outputs/causal_redundancy_visualization_v1")
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--keep_ratios", nargs="+", type=float, default=[0.5, 0.3, 0.1])
    p.add_argument("--samples_per_suite", type=int, default=64)
    p.add_argument("--max_visual_frames", type=int, default=8)
    p.add_argument("--video_suite", default="libero_spatial")
    p.add_argument("--video_episode", type=int, default=0)
    p.add_argument("--video_keep_ratio", type=float, default=0.1)
    p.add_argument("--lambda_redundancy", type=float, default=0.05)
    p.add_argument("--candidate_ratio", type=float, default=2.0)
    p.add_argument("--coarse_grid", type=int, default=8)
    p.add_argument("--sim_thresholds", nargs="+", type=float, default=[0.85, 0.90, 0.95])
    p.add_argument("--fps", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--selection_device", default="cuda")
    p.add_argument("--max_shards", type=int, default=-1)
    return p.parse_args()


def normalize01(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = float(x.min(initial=0.0)), float(x.max(initial=0.0))
    if hi - lo < 1e-8:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def iter_cache_records(cache_dir: Path, max_shards: int = -1):
    index = json.loads((cache_dir / "index.json").read_text())
    for si, shard in enumerate(index["shards"]):
        if max_shards >= 0 and si >= max_shards:
            break
        try:
            obj = torch.load(str(cache_dir / "shards" / shard["file"]), map_location="cpu", mmap=True)
        except TypeError:
            obj = torch.load(cache_dir / "shards" / shard["file"], map_location="cpu")
        metas = obj["meta"]
        for i, meta in enumerate(metas):
            yield {
                "token_feat": obj["token_feat"][i],
                "pos": obj["pos"][i],
                "cam_id": obj["cam_id"][i],
                "scores": obj["teacher"][i],
                "meta": meta,
            }


def select_causal_topk(scores: np.ndarray, keep_ratio: float, cam_ids: np.ndarray) -> np.ndarray:
    return topk_mask(scores, keep_ratio, cam_ids, per_camera=True)


def select_causal_mmr(
    token_feat: torch.Tensor,
    scores: np.ndarray,
    keep_ratio: float,
    cam_ids: np.ndarray,
    *,
    lambda_redundancy: float,
    candidate_ratio: float,
) -> np.ndarray:
    """MMR replacement with the same per-camera budgets as causal Top-K."""
    device = token_feat.device
    scores_t = torch.as_tensor(scores, dtype=torch.float32, device=device)
    mask = torch.zeros(scores_t.numel(), dtype=torch.bool, device=device)
    causal_mask = select_causal_topk(scores, keep_ratio, cam_ids)
    for cam in sorted(set(cam_ids.tolist())):
        idx_np = np.where(cam_ids == cam)[0]
        k = int(causal_mask[idx_np].sum())
        if k <= 0:
            continue
        idx = torch.as_tensor(idx_np, dtype=torch.long, device=device)
        local_sel = redundancy_select_indices(
            token_feat[idx],
            scores_t[idx],
            k,
            mode="greedy",
            lambda_redundancy=lambda_redundancy,
            candidate_ratio=candidate_ratio,
        )
        mask[idx[local_sel]] = True
    return mask.cpu().numpy().astype(bool)


def pairwise_metrics(token_feat: torch.Tensor, mask: np.ndarray, thresholds: list[float]) -> dict[str, float]:
    idx = torch.as_tensor(np.where(mask)[0], dtype=torch.long)
    if idx.numel() <= 1:
        return {"mean_pairwise_cos": 0.0, "mean_nearest_cos": 0.0, **{f"frac_nn_gt_{t:.2f}": 0.0 for t in thresholds}}
    feat = F.normalize(token_feat[idx].float(), dim=-1)
    sim = feat @ feat.T
    n = int(idx.numel())
    off_sum = (sim.sum() - n).item()
    sim.fill_diagonal_(-1.0)
    nearest = sim.max(dim=1).values
    out = {
        "mean_pairwise_cos": float(off_sum / max(1, n * (n - 1))),
        "mean_nearest_cos": float(nearest.mean().item()),
    }
    for t in thresholds:
        out[f"frac_nn_gt_{t:.2f}"] = float((nearest > float(t)).float().mean().item())
    return out


def spatial_metrics(mask: np.ndarray, pos: np.ndarray, cam_ids: np.ndarray, coarse_grid: int) -> dict[str, float]:
    selected = np.where(mask)[0]
    if selected.size == 0:
        return {"occupied_cells": 0.0, "cell_duplicate_frac": 0.0, "max_cell_load_frac": 0.0}
    occupied_total = 0
    duplicate_total = 0
    max_load = 0
    for cam in sorted(set(cam_ids.tolist())):
        idx = selected[cam_ids[selected] == cam]
        if idx.size == 0:
            continue
        xy = np.clip(pos[idx, :2], 0.0, 0.999999)
        cell = (np.floor(xy[:, 0] * coarse_grid).astype(np.int64) * coarse_grid +
                np.floor(xy[:, 1] * coarse_grid).astype(np.int64))
        counts = np.bincount(cell, minlength=coarse_grid * coarse_grid)
        occupied = int((counts > 0).sum())
        occupied_total += occupied
        duplicate_total += int(idx.size - occupied)
        max_load = max(max_load, int(counts.max(initial=0)))
    return {
        "occupied_cells": float(occupied_total),
        "cell_duplicate_frac": float(duplicate_total / max(1, selected.size)),
        "max_cell_load_frac": float(max_load / max(1, selected.size)),
    }


def sorted_selected_similarity(token_feat: torch.Tensor, mask: np.ndarray, cam_ids: np.ndarray, pos: np.ndarray) -> np.ndarray:
    idx = np.where(mask)[0]
    if idx.size <= 1:
        return np.zeros((1, 1), dtype=np.float32)
    order = sorted(idx.tolist(), key=lambda i: (int(cam_ids[i]), float(pos[i, 0]), float(pos[i, 1])))
    idx_t = torch.as_tensor(order, dtype=torch.long)
    feat = F.normalize(token_feat[idx_t].float(), dim=-1)
    sim = (feat @ feat.T).cpu().numpy().astype(np.float32)
    return sim


def mask_grid(mask: np.ndarray, cam_ids: np.ndarray, values: np.ndarray | None = None) -> np.ndarray:
    cams = sorted(set(cam_ids.tolist()))
    grids = []
    for cam in cams:
        idx = np.where(cam_ids == cam)[0]
        h, w = grid_shape(idx.size)
        arr = np.zeros(h * w, dtype=np.float32)
        if values is None:
            arr[: idx.size] = mask[idx].astype(np.float32)
        else:
            arr[: idx.size] = values[idx].astype(np.float32)
        grids.append(arr.reshape(h, w))
    return np.concatenate(grids, axis=1)


def replacement_rgb(causal: np.ndarray, mmr: np.ndarray, cam_ids: np.ndarray) -> np.ndarray:
    cams = sorted(set(cam_ids.tolist()))
    panels = []
    for cam in cams:
        idx = np.where(cam_ids == cam)[0]
        h, w = grid_shape(idx.size)
        rgb = np.ones((h * w, 3), dtype=np.float32) * 0.92
        c = causal[idx]
        m = mmr[idx]
        overlap = c & m
        causal_only = c & ~m
        mmr_only = ~c & m
        neither = ~c & ~m
        rgb[: idx.size][neither] = np.array([0.25, 0.25, 0.25])  # both pruned
        rgb[: idx.size][overlap] = np.array([0.20, 0.75, 0.25])  # both keep
        rgb[: idx.size][causal_only] = np.array([0.90, 0.20, 0.20])  # removed by MMR
        rgb[: idx.size][mmr_only] = np.array([0.15, 0.35, 0.95])  # replacement
        panels.append(rgb.reshape(h, w, 3))
    return np.concatenate(panels, axis=1)


def make_contact_sheet(rec: dict, keep_ratio: float, causal: np.ndarray, mmr: np.ndarray, metrics: dict, out_file: Path):
    token_feat = rec["token_feat"]
    scores = normalize01(rec["scores"].numpy())
    pos = rec["pos"].numpy()
    cam_ids = rec["cam_id"].numpy()
    sim_c = sorted_selected_similarity(token_feat, causal, cam_ids, pos)
    sim_m = sorted_selected_similarity(token_feat, mmr, cam_ids, pos)
    rep = replacement_rgb(causal, mmr, cam_ids)
    score_grid = mask_grid(np.ones_like(causal, dtype=bool), cam_ids, scores)
    causal_grid = mask_grid(causal, cam_ids)
    mmr_grid = mask_grid(mmr, cam_ids)

    meta = rec["meta"]
    fig = plt.figure(figsize=(14, 9), dpi=150)
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15])
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[0, 2]),
        fig.add_subplot(gs[0, 3]),
        fig.add_subplot(gs[1, 0:2]),
        fig.add_subplot(gs[1, 2:4]),
    ]
    im0 = axes[0].imshow(score_grid, cmap="magma", vmin=0, vmax=1)
    axes[0].set_title("Gradient-causal score")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    axes[1].imshow(causal_grid, cmap="Greens", vmin=0, vmax=1)
    axes[1].set_title("Single causal Top-K")
    axes[2].imshow(mmr_grid, cmap="Blues", vmin=0, vmax=1)
    axes[2].set_title("Causal + MMR replacement")
    axes[3].imshow(rep)
    axes[3].set_title("Replacement map")
    axes[3].text(
        0.02,
        -0.12,
        "green=both keep, red=causal-only, blue=MMR-only, gray=both prune",
        transform=axes[3].transAxes,
        fontsize=7,
    )
    im4 = axes[4].imshow(sim_c, cmap="viridis", vmin=0, vmax=1)
    axes[4].set_title("Selected-token cosine: causal Top-K")
    plt.colorbar(im4, ax=axes[4], fraction=0.046, pad=0.02)
    im5 = axes[5].imshow(sim_m, cmap="viridis", vmin=0, vmax=1)
    axes[5].set_title("Selected-token cosine: causal+MMR")
    plt.colorbar(im5, ax=axes[5], fraction=0.046, pad=0.02)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    title = (
        f"{meta['suite']} ep={meta['episode_index']} step={meta['step_index']} keep={keep_ratio:.2f} | "
        f"mean NN cos causal={metrics['causal_mean_nearest_cos']:.3f}, MMR={metrics['mmr_mean_nearest_cos']:.3f} | "
        f"replacement={metrics['replace_frac']:.2%}"
    )
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file)
    plt.close(fig)


def png_to_bgr(path: Path, width: int = 1400) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    if w != width:
        scale = width / w
        img = cv2.resize(img, (width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    args = parse_args()
    np.random.seed(args.seed)
    cache_dir = Path(args.cache_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    collected = {s: [] for s in args.suites}
    video_records = []
    for rec in iter_cache_records(cache_dir, args.max_shards):
        suite = str(rec["meta"]["suite"])
        if suite in collected and len(collected[suite]) < args.samples_per_suite:
            collected[suite].append(rec)
        if (
            suite == args.video_suite
            and int(rec["meta"]["episode_index"]) == int(args.video_episode)
            and len(video_records) < args.max_visual_frames
        ):
            video_records.append(rec)
        if all(len(v) >= args.samples_per_suite for v in collected.values()) and len(video_records) >= args.max_visual_frames:
            break

    rows = []
    visual_pngs = []
    for suite, records in collected.items():
        for rec_idx, rec in enumerate(records):
            device = args.selection_device if (args.selection_device == "cpu" or torch.cuda.is_available()) else "cpu"
            token_feat = rec["token_feat"].to(device=device, dtype=torch.float32, non_blocking=True)
            scores = normalize01(rec["scores"].numpy())
            pos = rec["pos"].numpy()
            cam_ids = rec["cam_id"].numpy()
            for keep_ratio in args.keep_ratios:
                causal = select_causal_topk(scores, keep_ratio, cam_ids)
                mmr = select_causal_mmr(
                    token_feat,
                    scores,
                    keep_ratio,
                    cam_ids,
                    lambda_redundancy=args.lambda_redundancy,
                    candidate_ratio=args.candidate_ratio,
                )
                c_pair = pairwise_metrics(token_feat, causal, args.sim_thresholds)
                m_pair = pairwise_metrics(token_feat, mmr, args.sim_thresholds)
                c_sp = spatial_metrics(causal, pos, cam_ids, args.coarse_grid)
                m_sp = spatial_metrics(mmr, pos, cam_ids, args.coarse_grid)
                inter = int((causal & mmr).sum())
                k = int(causal.sum())
                row = {
                    "suite": suite,
                    "episode_index": int(rec["meta"]["episode_index"]),
                    "step_index": int(rec["meta"]["step_index"]),
                    "keep_ratio": float(keep_ratio),
                    "k": k,
                    "overlap_frac": inter / max(1, k),
                    "replace_frac": 1.0 - inter / max(1, k),
                }
                for key, val in c_pair.items():
                    row[f"causal_{key}"] = val
                for key, val in m_pair.items():
                    row[f"mmr_{key}"] = val
                for key, val in c_sp.items():
                    row[f"causal_{key}"] = val
                for key, val in m_sp.items():
                    row[f"mmr_{key}"] = val
                rows.append(row)

                if rec_idx < args.max_visual_frames and keep_ratio in {args.keep_ratios[0], args.keep_ratios[-1]}:
                    png = out / "frames" / f"{suite}_rec{rec_idx:03d}_keep{keep_ratio:.2f}.png"
                    make_contact_sheet(rec, keep_ratio, causal, mmr, row, png)
                    visual_pngs.append(png)

    csv_path = out / "redundancy_metrics.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Aggregate summary.
    by_key: dict[tuple[str, float], list[dict]] = defaultdict(list)
    for r in rows:
        by_key[(r["suite"], r["keep_ratio"])].append(r)
    summary_rows = []
    metric_names = [
        "causal_mean_nearest_cos",
        "mmr_mean_nearest_cos",
        "causal_mean_pairwise_cos",
        "mmr_mean_pairwise_cos",
        "causal_frac_nn_gt_0.90",
        "mmr_frac_nn_gt_0.90",
        "causal_cell_duplicate_frac",
        "mmr_cell_duplicate_frac",
        "replace_frac",
        "overlap_frac",
    ]
    for (suite, keep), vals in sorted(by_key.items()):
        row = {"suite": suite, "keep_ratio": keep, "num_states": len(vals)}
        for m in metric_names:
            if m in vals[0]:
                row[m] = float(np.mean([v[m] for v in vals]))
        summary_rows.append(row)

    summary_csv = out / "redundancy_summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Bar plot: nearest cosine and duplicate-cell fraction.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), dpi=150)
    labels = [f"{r['suite'].replace('libero_', '')}\\nkeep={r['keep_ratio']:.1f}" for r in summary_rows]
    x = np.arange(len(summary_rows))
    width = 0.38
    axes[0].bar(x - width / 2, [r["causal_mean_nearest_cos"] for r in summary_rows], width, label="causal top-k")
    axes[0].bar(x + width / 2, [r["mmr_mean_nearest_cos"] for r in summary_rows], width, label="causal+MMR")
    axes[0].set_title("Nearest selected-token cosine (lower = less redundant)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    axes[0].legend()
    axes[1].bar(x - width / 2, [r["causal_cell_duplicate_frac"] for r in summary_rows], width, label="causal top-k")
    axes[1].bar(x + width / 2, [r["mmr_cell_duplicate_frac"] for r in summary_rows], width, label="causal+MMR")
    axes[1].set_title("Coarse-cell duplicate fraction (lower = better coverage)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "aggregate_redundancy_bars.png")
    plt.close(fig)

    # MP4 for a single episode/keep ratio.
    video_pngs = []
    for i, rec in enumerate(video_records):
        device = args.selection_device if (args.selection_device == "cpu" or torch.cuda.is_available()) else "cpu"
        token_feat = rec["token_feat"].to(device=device, dtype=torch.float32, non_blocking=True)
        scores = normalize01(rec["scores"].numpy())
        pos = rec["pos"].numpy()
        cam_ids = rec["cam_id"].numpy()
        causal = select_causal_topk(scores, args.video_keep_ratio, cam_ids)
        mmr = select_causal_mmr(
            token_feat,
            scores,
            args.video_keep_ratio,
            cam_ids,
            lambda_redundancy=args.lambda_redundancy,
            candidate_ratio=args.candidate_ratio,
        )
        c_pair = pairwise_metrics(token_feat, causal, args.sim_thresholds)
        m_pair = pairwise_metrics(token_feat, mmr, args.sim_thresholds)
        inter = int((causal & mmr).sum())
        k = int(causal.sum())
        metrics = {
            "causal_mean_nearest_cos": c_pair["mean_nearest_cos"],
            "mmr_mean_nearest_cos": m_pair["mean_nearest_cos"],
            "replace_frac": 1.0 - inter / max(1, k),
        }
        png = out / "video_frames" / f"{args.video_suite}_ep{args.video_episode:04d}_{i:03d}_keep{args.video_keep_ratio:.2f}.png"
        make_contact_sheet(rec, args.video_keep_ratio, causal, mmr, metrics, png)
        video_pngs.append(png)
    if video_pngs:
        mp4 = out / f"redundancy_pattern_{args.video_suite}_ep{args.video_episode:04d}_keep{args.video_keep_ratio:.2f}.mp4"
        frames = [png_to_bgr(p) for p in video_pngs]
        imageio.mimsave(mp4, frames, fps=args.fps, macro_block_size=16)

    # Markdown explanation.
    md = out / "README.md"
    overall = defaultdict(list)
    for r in summary_rows:
        overall[r["keep_ratio"]].append(r)
    with md.open("w") as f:
        f.write("# Causal Top-K Redundancy Visualization\n\n")
        f.write("This diagnostic compares single-score causal Top-K with same-budget causal+MMR replacement. ")
        f.write("If causal Top-K has higher selected-token cosine similarity or more duplicate coarse cells, it indicates token redundancy.\n\n")
        f.write("## Aggregate Metrics\n\n")
        f.write("| keep | states | causal NN cos | MMR NN cos | causal dup-cell | MMR dup-cell | replaced tokens |\n")
        f.write("|---:|---:|---:|---:|---:|---:|---:|\n")
        for keep, vals in sorted(overall.items()):
            n = int(sum(v["num_states"] for v in vals))
            def mean(k):
                return float(np.mean([v[k] for v in vals]))
            f.write(
                f"| {keep:.2f} | {n} | {mean('causal_mean_nearest_cos'):.4f} | {mean('mmr_mean_nearest_cos'):.4f} | "
                f"{mean('causal_cell_duplicate_frac'):.4f} | {mean('mmr_cell_duplicate_frac'):.4f} | {mean('replace_frac'):.2%} |\n"
            )
        f.write("\n## Files\n\n")
        f.write(f"- Raw metrics: `{csv_path.name}`\n")
        f.write(f"- Summary metrics: `{summary_csv.name}`\n")
        f.write("- Aggregate bar plot: `aggregate_redundancy_bars.png`\n")
        if video_pngs:
            f.write(f"- MP4 sparsity/redundancy pattern: `{mp4.name}`\n")
        f.write("\n## Color Legend\n\n")
        f.write("- Green: selected by both causal Top-K and causal+MMR.\n")
        f.write("- Red: selected by causal Top-K but replaced by MMR, likely redundant.\n")
        f.write("- Blue: selected by MMR replacement under the same budget.\n")
        f.write("- Gray: pruned by both methods.\n")

    print(f"[DONE] wrote {out}")
    print(f"[DONE] summary {md}")


if __name__ == "__main__":
    main()
