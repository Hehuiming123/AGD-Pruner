#!/usr/bin/env python3
"""Render image-overlay videos for causal Top-K redundancy diagnostics.

The older redundancy visualization used abstract token grids and selected-token
cosine matrices.  That is useful for measurement, but it is hard to read as a
rollout.  This script keeps the same diagnostic question and overlays the masks
directly on saved RLDS images:

    Can same-budget MMR replace part of causal Top-K with less redundant tokens?

For each frame we draw both camera views and color each visual token cell:

* green outline: kept by both causal Top-K and causal+MMR;
* red: kept only by causal Top-K, then replaced by MMR;
* blue: selected only by MMR under the same token budget;
* dark gray: pruned by both.

The total kept token count is unchanged.  Only the identity of selected tokens
changes.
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

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-openvla-causal-redundancy-overlay")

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
    p.add_argument("--label_dir", default="outputs/causal_pruning_v1_self_action_labels_full")
    p.add_argument("--cache_dir", default="outputs/causal_pruning_v1_self_action_feature_cache_full")
    p.add_argument("--output_dir", default="outputs/causal_topk_redundancy_overlay")
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--episodes", nargs="*", type=int, default=None)
    p.add_argument("--num_episodes", type=int, default=5)
    p.add_argument("--keep_ratios", nargs="+", type=float, default=[0.5, 0.3, 0.1])
    p.add_argument("--score_key", default="causal_scores_log1p_sum_norm")
    p.add_argument("--fps", type=int, default=2)
    p.add_argument("--max_frames", type=int, default=80)
    p.add_argument("--lambda_redundancy", type=float, default=0.05)
    p.add_argument("--candidate_ratio", type=float, default=2.0)
    p.add_argument("--selection_device", default="cuda")
    p.add_argument("--alpha", type=float, default=0.58)
    p.add_argument("--draw_grid", action="store_true")
    p.add_argument("--make_contact_sheets", action="store_true")
    p.add_argument("--write_combined_by_keep", action="store_true")
    p.add_argument("--max_shards", type=int, default=-1)
    return p.parse_args()


def decode_record_image(rec: dict, cam: int) -> np.ndarray:
    raw = rec.get("images", [None, None])[cam]
    if raw is None:
        raise ValueError("Label record has no saved image bytes; regenerate labels with image_storage=jpg.")
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode saved JPEG image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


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
        shard_path = cache_dir / "shards" / shard["file"]
        try:
            obj = torch.load(str(shard_path), map_location="cpu", mmap=True)
        except TypeError:
            obj = torch.load(shard_path, map_location="cpu")
        for i, meta in enumerate(obj["meta"]):
            yield {
                "token_feat": obj["token_feat"][i],
                "pos": obj["pos"][i],
                "cam_id": obj["cam_id"][i],
                "teacher": obj["teacher"][i],
                "meta": meta,
            }


def make_key(suite: str, episode_index: int, step_index: int) -> tuple[str, int, int]:
    return (str(suite), int(episode_index), int(step_index))


def load_label_records(label_dir: Path, suite: str, episodes: list[int] | None, num_episodes: int, max_frames: int):
    label_path = label_dir / f"gradient_labels_{suite}.pkl"
    records = pickle.load(open(label_path, "rb"))
    grouped: dict[int, list[dict]] = defaultdict(list)
    for rec in records:
        if rec.get("images") is None:
            continue
        grouped[int(rec["episode_index"])].append(rec)
    episode_ids = episodes if episodes is not None else sorted(grouped)[:num_episodes]
    selected = []
    for ep in episode_ids:
        frames = sorted(grouped.get(ep, []), key=lambda r: (int(r.get("step_index", 0)), int(r.get("sample_rank_in_episode", 0))))
        selected.extend(frames[:max_frames])
    return selected, episode_ids


def load_matching_cache(cache_dir: Path, label_records: list[dict], max_shards: int) -> dict[tuple[str, int, int], dict]:
    needed = {
        make_key(r["suite"], r["episode_index"], r["step_index"])
        for r in label_records
    }
    found = {}
    for rec in iter_cache_records(cache_dir, max_shards=max_shards):
        m = rec["meta"]
        key = make_key(m["suite"], m["episode_index"], m["step_index"])
        if key in needed:
            found[key] = rec
            if len(found) == len(needed):
                break
    missing = sorted(needed - set(found))
    if missing:
        raise RuntimeError(f"Missing {len(missing)} feature-cache records, first missing={missing[:3]}")
    return found


def select_causal_topk(scores: np.ndarray, keep_ratio: float, cam_ids: np.ndarray) -> np.ndarray:
    return topk_mask(scores, keep_ratio, cam_ids, per_camera=True)


def select_causal_mmr(
    token_feat: torch.Tensor,
    scores: np.ndarray,
    keep_ratio: float,
    cam_ids: np.ndarray,
    lambda_redundancy: float,
    candidate_ratio: float,
) -> np.ndarray:
    """Same per-camera budget as causal Top-K, but MMR within each camera."""
    device = token_feat.device
    scores_t = torch.as_tensor(scores, dtype=torch.float32, device=device)
    causal = select_causal_topk(scores, keep_ratio, cam_ids)
    out = torch.zeros(scores_t.numel(), dtype=torch.bool, device=device)
    for cam in sorted(set(cam_ids.tolist())):
        idx_np = np.where(cam_ids == cam)[0]
        k = int(causal[idx_np].sum())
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
        out[idx[local_sel]] = True
    return out.cpu().numpy().astype(bool)


def nearest_cos(token_feat: torch.Tensor, mask: np.ndarray) -> float:
    idx = torch.as_tensor(np.where(mask)[0], dtype=torch.long, device=token_feat.device)
    if idx.numel() <= 1:
        return 0.0
    feat = F.normalize(token_feat[idx].float(), dim=-1)
    sim = feat @ feat.T
    sim.fill_diagonal_(-1.0)
    return float(sim.max(dim=1).values.mean().item())


def overlay_replacement(
    image: np.ndarray,
    causal_keep: np.ndarray,
    mmr_keep: np.ndarray,
    alpha: float,
    draw_grid: bool,
) -> np.ndarray:
    img = image.copy()
    h, w = img.shape[:2]
    n = int(causal_keep.size)
    gh, gw = grid_shape(n)
    overlay = img.copy()

    both_keep = causal_keep & mmr_keep
    causal_only = causal_keep & ~mmr_keep
    mmr_only = ~causal_keep & mmr_keep
    both_prune = ~causal_keep & ~mmr_keep

    colors = {
        "both_prune": np.array([42, 42, 42], dtype=np.uint8),
        "causal_only": np.array([250, 45, 35], dtype=np.uint8),
        "mmr_only": np.array([35, 105, 255], dtype=np.uint8),
    }

    for idx in range(n):
        row = idx // gw
        col = idx % gw
        x0 = int(round(col * w / gw))
        x1 = int(round((col + 1) * w / gw))
        y0 = int(round(row * h / gh))
        y1 = int(round((row + 1) * h / gh))
        color = None
        if both_prune[idx]:
            color = colors["both_prune"]
        elif causal_only[idx]:
            color = colors["causal_only"]
        elif mmr_only[idx]:
            color = colors["mmr_only"]
        if color is not None:
            overlay[y0:y1, x0:x1] = (
                (1.0 - alpha) * overlay[y0:y1, x0:x1].astype(np.float32)
                + alpha * color.astype(np.float32)
            ).astype(np.uint8)
        elif both_keep[idx]:
            cv2.rectangle(overlay, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), (45, 230, 80), 1)
        if draw_grid:
            cv2.rectangle(overlay, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), (245, 245, 245), 1)

    return overlay


def add_token_axis(panel: np.ndarray, n_tokens: int, cam_name: str) -> np.ndarray:
    """Add explicit token row/column axes around an image panel."""
    gh, gw = grid_shape(n_tokens)
    h, w = panel.shape[:2]
    left, bottom, top = 46, 30, 26
    canvas = np.full((h + top + bottom, w + left, 3), 245, dtype=np.uint8)
    canvas[top:top + h, left:left + w] = panel
    cv2.putText(canvas, cam_name, (left + 8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(canvas, "token col", (left + max(4, w // 2 - 42), top + h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(canvas, "row", (8, top + max(18, h // 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (40, 40, 40), 1, cv2.LINE_AA)
    for c in range(0, gw, max(1, gw // 4)):
        x = left + int(round((c + 0.5) * w / gw))
        cv2.putText(canvas, str(c), (x - 6, top + h + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 80, 80), 1, cv2.LINE_AA)
    for r in range(0, gh, max(1, gh // 4)):
        y = top + int(round((r + 0.5) * h / gh))
        cv2.putText(canvas, str(r), (left - 30, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 80, 80), 1, cv2.LINE_AA)
    return canvas


def add_text_bar(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    h, w = frame.shape[:2]
    bar_h = 34 + 22 * len(lines)
    canvas = np.full((h + bar_h, w, 3), 245, dtype=np.uint8)
    canvas[:h] = frame
    y = h + 25
    for line in lines:
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
        y += 22
    return canvas


def build_frame(label_rec: dict, cache_rec: dict, keep_ratio: float, args) -> tuple[np.ndarray, dict]:
    device = args.selection_device if (args.selection_device == "cpu" or torch.cuda.is_available()) else "cpu"
    token_feat = cache_rec["token_feat"].to(device=device, dtype=torch.float32, non_blocking=True)
    cam_ids = cache_rec["cam_id"].numpy()
    scores = normalize01(np.asarray(label_rec[args.score_key], dtype=np.float32))
    causal = select_causal_topk(scores, keep_ratio, cam_ids)
    mmr = select_causal_mmr(
        token_feat,
        scores,
        keep_ratio,
        cam_ids,
        lambda_redundancy=args.lambda_redundancy,
        candidate_ratio=args.candidate_ratio,
    )

    per_cam = []
    panels = []
    cams = sorted(set(cam_ids.tolist()))
    for cam in cams:
        idx = np.where(cam_ids == cam)[0]
        image = decode_record_image(label_rec, int(cam))
        overlay = overlay_replacement(image, causal[idx], mmr[idx], args.alpha, args.draw_grid)
        name = "agentview" if int(cam) == 0 else "wrist"
        panels.append(add_token_axis(overlay, int(idx.size), name))
        per_cam.append((cam, int(idx.size), int(causal[idx].sum()), int((causal[idx] & mmr[idx]).sum())))
    frame = np.concatenate(panels, axis=1)

    k = int(causal.sum())
    overlap = int((causal & mmr).sum())
    replace_frac = 1.0 - overlap / max(1, k)
    metrics = {
        "k": k,
        "overlap": overlap,
        "replace_frac": replace_frac,
        "causal_nn_cos": nearest_cos(token_feat, causal),
        "mmr_nn_cos": nearest_cos(token_feat, mmr),
    }
    lines = [
        f"{label_rec['suite']} ep={label_rec['episode_index']} step={label_rec['step_index']} keep={keep_ratio:.2f} prune={1.0-keep_ratio:.0%} K={k}/{causal.size}",
        f"green=both keep | red=causal-only/redundant candidate | blue=MMR replacement | dark gray=both prune",
        f"replace={replace_frac:.1%}  nearest-cos causal={metrics['causal_nn_cos']:.3f} -> MMR={metrics['mmr_nn_cos']:.3f}",
        f"instruction: {str(label_rec.get('instruction', label_rec.get('language_instruction', '')))[:130]}",
    ]
    return add_text_bar(frame, lines), metrics


def make_contact_sheet(frames: list[np.ndarray], title: str, out_path: Path):
    if not frames:
        return
    thumbs = []
    for fr in frames:
        h, w = fr.shape[:2]
        target_w = 760
        scale = target_w / w
        thumbs.append(cv2.resize(fr, (target_w, int(round(h * scale))), interpolation=cv2.INTER_AREA))
    rows = []
    for i in range(0, len(thumbs), 2):
        row = thumbs[i] if i + 1 >= len(thumbs) else np.concatenate([thumbs[i], thumbs[i + 1]], axis=1)
        rows.append(row)
    max_w = max(r.shape[1] for r in rows)
    padded = []
    for r in rows:
        if r.shape[1] < max_w:
            pad = np.full((r.shape[0], max_w - r.shape[1], 3), 245, dtype=np.uint8)
            r = np.concatenate([r, pad], axis=1)
        padded.append(r)
    sheet = np.concatenate(padded, axis=0)
    top = np.full((42, sheet.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(top, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(out_path, np.concatenate([top, sheet], axis=0))


def write_video(ep_records: list[dict], cache_by_key: dict, keep_ratio: float, args, out_path: Path):
    frames = []
    metric_rows = []
    for rec in ep_records:
        key = make_key(rec["suite"], rec["episode_index"], rec["step_index"])
        frame, metrics = build_frame(rec, cache_by_key[key], keep_ratio, args)
        frames.append(frame)
        metric_rows.append({
            "suite": rec["suite"],
            "episode_index": int(rec["episode_index"]),
            "step_index": int(rec["step_index"]),
            "keep_ratio": keep_ratio,
            **metrics,
        })
    if not frames:
        return []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out_path, fps=args.fps, codec="libx264", quality=8, macro_block_size=1)
    try:
        for fr in frames:
            writer.append_data(fr)
    finally:
        writer.close()
    return metric_rows, frames


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels, episode_ids = load_label_records(
        Path(args.label_dir),
        args.suite,
        args.episodes,
        args.num_episodes,
        args.max_frames,
    )
    cache_by_key = load_matching_cache(Path(args.cache_dir), labels, args.max_shards)
    grouped: dict[int, list[dict]] = defaultdict(list)
    for rec in labels:
        grouped[int(rec["episode_index"])].append(rec)

    all_metrics = []
    combined_frames_by_keep: dict[float, list[np.ndarray]] = defaultdict(list)
    cards = [
        "<html><body><h1>Causal Top-K Redundancy Overlay Videos</h1>",
        "<p>Green: both keep. Red: causal Top-K only, replaced by MMR. Blue: MMR replacement under the same K. Dark gray: both prune.</p>",
        "<p>Axes denote visual-token grid row/column inside each camera view.</p>",
    ]
    for keep_ratio in args.keep_ratios:
        for ep in episode_ids:
            ep_records = sorted(grouped.get(ep, []), key=lambda r: (int(r.get("step_index", 0)), int(r.get("sample_rank_in_episode", 0))))
            if not ep_records:
                continue
            name = f"{args.suite}_ep{ep:04d}_keep{keep_ratio:.2f}_causal_topk_vs_mmr_overlay.mp4"
            metrics, frames = write_video(ep_records, cache_by_key, keep_ratio, args, out / name)
            all_metrics.extend(metrics)
            if args.write_combined_by_keep:
                combined_frames_by_keep[keep_ratio].extend(frames)
            if args.make_contact_sheets:
                sheet = out / "contact_sheets" / name.replace(".mp4", ".png")
                make_contact_sheet(frames[: min(6, len(frames))], f"{args.suite} ep={ep} keep={keep_ratio:.2f}", sheet)
            cards.append(
                f"<h2>{html.escape(name)}</h2>"
                f"<video src='{html.escape(name)}' controls loop muted width='1280'></video>"
            )
            print(out / name)

    if args.write_combined_by_keep:
        for keep_ratio, frames in sorted(combined_frames_by_keep.items()):
            if not frames:
                continue
            combined_name = f"{args.suite}_keep{keep_ratio:.2f}_combined_episodes_causal_topk_vs_mmr_overlay.mp4"
            combined_path = out / combined_name
            writer = imageio.get_writer(combined_path, fps=args.fps, codec="libx264", quality=8, macro_block_size=1)
            try:
                for fr in frames:
                    writer.append_data(fr)
            finally:
                writer.close()
            cards.append(
                f"<h2>Combined: {html.escape(combined_name)}</h2>"
                f"<video src='{html.escape(combined_name)}' controls loop muted width='1280'></video>"
            )
            print(combined_path)

    # Lightweight CSV without requiring pandas.
    if all_metrics:
        import csv

        csv_path = out / "overlay_metrics.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_metrics[0].keys()))
            writer.writeheader()
            writer.writerows(all_metrics)
        by_keep = defaultdict(list)
        for r in all_metrics:
            by_keep[float(r["keep_ratio"])].append(r)
        md = out / "README.md"
        with md.open("w") as f:
            f.write("# Causal Top-K Redundancy Overlay Videos\n\n")
            f.write("This version overlays the same-budget causal Top-K vs causal+MMR replacement mask on real saved rollout frames.\n\n")
            f.write("## How To Read\n\n")
            f.write("- Green outline: token kept by both selectors.\n")
            f.write("- Red: token kept by causal Top-K but removed by MMR; these are candidate redundant tokens.\n")
            f.write("- Blue: token added by MMR under the same total token budget.\n")
            f.write("- Dark gray: token pruned by both selectors.\n")
            f.write("- The token row/column axes correspond to the visual-token grid for each camera, not image pixels.\n\n")
            f.write("## Summary\n\n")
            f.write("| keep | frames | mean replace | causal NN cos | MMR NN cos |\n")
            f.write("|---:|---:|---:|---:|---:|\n")
            for keep, vals in sorted(by_keep.items()):
                mean = lambda k: float(np.mean([v[k] for v in vals]))
                f.write(
                    f"| {keep:.2f} | {len(vals)} | {mean('replace_frac'):.2%} | "
                    f"{mean('causal_nn_cos'):.4f} | {mean('mmr_nn_cos'):.4f} |\n"
                )
            f.write(f"\nRaw metrics: `{csv_path.name}`\n")
        cards.append(f"<p>Summary: <a href='README.md'>README.md</a></p>")
        cards.append(f"<p>Raw metrics: <a href='{csv_path.name}'>{csv_path.name}</a></p>")
    cards.append("</body></html>")
    (out / "index.html").write_text("\n".join(cards), encoding="utf-8")
    print(out / "index.html")


if __name__ == "__main__":
    main()
