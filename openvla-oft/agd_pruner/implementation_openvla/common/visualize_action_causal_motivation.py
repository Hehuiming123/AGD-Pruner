#!/usr/bin/env python3
"""Create motivation visualizations for action-gradient token pruning.

This diagnostic is deliberately lightweight: it reads saved causal-label records
and optional cached token features, then produces visual evidence for four
claims that motivate the method:

1. gradient-sensitivity scores are sharper and more action-specific than attention;
2. same-budget gradient top-k better differs from action/text/semantic top-k;
3. high causal tokens can be locally redundant in feature/space;
4. the relative importance of the two cameras changes across task stages.

No VLA forward pass is required.  It is safe to run while online evaluation is
using GPUs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-openvla-action-gradient-motivation")

import cv2
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.masks import grid_shape, topk_mask


METHODS = [
    ("causal", "causal_scores_log1p_sum_norm", "magma"),
    ("action_attn", "action_attention_scores", "viridis"),
    ("text_attn", "text_attention_scores", "cividis"),
    ("vl_semantic", "vl_semantic_attention_scores", "plasma"),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", default="outputs/causal_pruning_v1_self_action_labels_full")
    p.add_argument("--cache_dir", default="outputs/causal_pruning_v1_self_action_feature_cache_full")
    p.add_argument("--output_dir", default="outputs/action_causal_motivation_visuals")
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--num_episodes", type=int, default=2)
    p.add_argument("--max_frames_per_episode", type=int, default=20)
    p.add_argument("--keep_ratios", nargs="+", type=float, default=[0.5, 0.3, 0.1])
    p.add_argument("--video_keep_ratio", type=float, default=0.3)
    p.add_argument("--fps", type=int, default=2)
    p.add_argument("--alpha", type=float, default=0.62)
    p.add_argument("--max_cache_shards", type=int, default=-1)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def decode_image(rec: dict, cam: int) -> np.ndarray:
    raw = rec.get("images", [None, None])[cam]
    if raw is None:
        raise ValueError("Label record has no saved JPEG images.")
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode image bytes.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def normalize01(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = float(x.min(initial=0.0)), float(x.max(initial=0.0))
    if hi - lo < 1e-8:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def norm_sum(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, 0.0, None)
    s = float(x.sum())
    if s <= 1e-12:
        return np.ones_like(x, dtype=np.float32) / max(1, x.size)
    return x / s


def cam_ids_for(n: int) -> np.ndarray:
    per = n // 2
    ids = np.zeros(n, dtype=np.int64)
    ids[per:] = 1
    return ids


def score_grid(scores: np.ndarray, cam: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    per = scores.size // 2
    local = normalize01(scores[cam * per : (cam + 1) * per])
    h, w = grid_shape(local.size)
    arr = np.zeros(h * w, dtype=np.float32)
    arr[: local.size] = local
    return arr.reshape(h, w)


def overlay_heat(image: np.ndarray, scores: np.ndarray, cam: int, cmap: str, alpha: float) -> np.ndarray:
    heat = score_grid(scores, cam)
    heat_img = cv2.resize(heat, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    cm = plt.get_cmap(cmap)
    color = (cm(heat_img)[..., :3] * 255).astype(np.uint8)
    return ((1 - alpha) * image.astype(np.float32) + alpha * color.astype(np.float32)).astype(np.uint8)


def make_keep(scores: np.ndarray, keep_ratio: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    return topk_mask(scores, keep_ratio, cam_ids_for(scores.size), per_camera=True).astype(bool)


def overlay_keep_compare(image: np.ndarray, keep_a: np.ndarray, keep_b: np.ndarray, alpha: float) -> np.ndarray:
    """A=causal, B=comparison. Gray both prune, red only causal keeps, blue only comparison keeps."""
    h, w = image.shape[:2]
    n = keep_a.size
    gh, gw = grid_shape(n)
    out = image.copy()
    colors = {
        "both_prune": np.array([50, 50, 50], dtype=np.uint8),
        "causal_only": np.array([245, 55, 45], dtype=np.uint8),
        "compare_only": np.array([40, 115, 255], dtype=np.uint8),
    }
    for idx in range(n):
        y, x = divmod(idx, gw)
        x0, x1 = int(round(x * w / gw)), int(round((x + 1) * w / gw))
        y0, y1 = int(round(y * h / gh)), int(round((y + 1) * h / gh))
        color = None
        if not keep_a[idx] and not keep_b[idx]:
            color = colors["both_prune"]
        elif keep_a[idx] and not keep_b[idx]:
            color = colors["causal_only"]
        elif (not keep_a[idx]) and keep_b[idx]:
            color = colors["compare_only"]
        if color is not None:
            out[y0:y1, x0:x1] = ((1 - alpha) * out[y0:y1, x0:x1].astype(np.float32) + alpha * color).astype(np.uint8)
        else:
            cv2.rectangle(out, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), (40, 230, 80), 1)
    return out


def add_bar(frame: np.ndarray, lines: List[str]) -> np.ndarray:
    h, w = frame.shape[:2]
    bar = 24 + 22 * len(lines)
    canvas = np.full((h + bar, w, 3), 245, dtype=np.uint8)
    canvas[:h] = frame
    y = h + 25
    for line in lines:
        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 20, 20), 1, cv2.LINE_AA)
        y += 22
    return canvas


def entropy(p: np.ndarray) -> float:
    p = norm_sum(p)
    return float(-(p * np.log(p + 1e-12)).sum() / math.log(max(2, p.size)))


def gini(x: np.ndarray) -> float:
    x = np.sort(np.clip(np.asarray(x, dtype=np.float64).reshape(-1), 0.0, None))
    if x.size == 0 or x.sum() <= 1e-12:
        return 0.0
    n = x.size
    return float((2 * np.arange(1, n + 1) @ x) / (n * x.sum()) - (n + 1) / n)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float((ra @ rb) / den) if den > 1e-12 else 0.0


def top_concentration(scores: np.ndarray, frac: float) -> float:
    p = norm_sum(scores)
    k = max(1, int(round(p.size * frac)))
    return float(np.sort(p)[-k:].sum())


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    den = int((a | b).sum())
    return float((a & b).sum() / den) if den else 1.0


def iter_cache(cache_dir: Path, max_shards: int = -1):
    index = json.loads((cache_dir / "index.json").read_text())
    for si, shard in enumerate(index["shards"]):
        if max_shards >= 0 and si >= max_shards:
            break
        try:
            obj = torch.load(str(cache_dir / "shards" / shard["file"]), map_location="cpu", mmap=True)
        except TypeError:
            obj = torch.load(cache_dir / "shards" / shard["file"], map_location="cpu")
        for i, meta in enumerate(obj["meta"]):
            yield meta, obj["token_feat"][i], obj["pos"][i], obj["cam_id"][i]


def key_of(rec_or_meta: dict) -> Tuple[str, int, int]:
    return (str(rec_or_meta["suite"]), int(rec_or_meta["episode_index"]), int(rec_or_meta["step_index"]))


def load_records(label_dir: Path, suites: List[str], num_episodes: int, max_frames: int) -> Dict[str, List[dict]]:
    out = {}
    for suite in suites:
        records = pickle.load(open(label_dir / f"gradient_labels_{suite}.pkl", "rb"))
        grouped = defaultdict(list)
        for r in records:
            if r.get("images") is not None:
                grouped[int(r["episode_index"])].append(r)
        selected = []
        for ep in sorted(grouped)[:num_episodes]:
            frames = sorted(grouped[ep], key=lambda r: (int(r["step_index"]), int(r.get("sample_rank_in_episode", 0))))
            selected.extend(frames[:max_frames])
        out[suite] = selected
    return out


def load_cache_for(cache_dir: Path, records_by_suite: Dict[str, List[dict]], max_shards: int) -> Dict[Tuple[str, int, int], dict]:
    needed = {key_of(r) for recs in records_by_suite.values() for r in recs}
    found = {}
    for meta, feat, pos, cam in iter_cache(cache_dir, max_shards=max_shards):
        k = key_of(meta)
        if k in needed:
            found[k] = {"feat": feat.float(), "pos": pos.numpy(), "cam": cam.numpy()}
            if len(found) == len(needed):
                break
    return found


def selected_redundancy(feat: torch.Tensor, mask: np.ndarray) -> Tuple[float, float]:
    idx = torch.as_tensor(np.where(mask)[0], dtype=torch.long)
    if idx.numel() <= 1:
        return 0.0, 0.0
    f = F.normalize(feat[idx].float(), dim=-1)
    sim = f @ f.T
    n = idx.numel()
    mean_pair = float(((sim.sum() - n) / max(1, n * (n - 1))).item())
    sim.fill_diagonal_(-1)
    mean_nn = float(sim.max(dim=1).values.mean().item())
    return mean_pair, mean_nn


def render_heat_contact(rec: dict, out_path: Path):
    fig, axes = plt.subplots(2, len(METHODS) + 1, figsize=(14, 6))
    for cam in [0, 1]:
        img = decode_image(rec, cam)
        axes[cam, 0].imshow(img)
        axes[cam, 0].set_title("agentview" if cam == 0 else "wrist")
        axes[cam, 0].axis("off")
        for j, (name, key, cmap) in enumerate(METHODS, start=1):
            axes[cam, j].imshow(overlay_heat(img, rec[key], cam, cmap, 0.58))
            axes[cam, j].set_title(name)
            axes[cam, j].axis("off")
    fig.suptitle(f"{rec['suite']} ep={rec['episode_index']} step={rec['step_index']} | {rec.get('instruction','')[:90]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_compare_video(records: List[dict], compare_key: str, compare_name: str, keep_ratio: float, out_path: Path, fps: int, alpha: float):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out_path, fps=fps, codec="libx264", quality=8)
    for rec in sorted(records, key=lambda r: (int(r["episode_index"]), int(r["step_index"]))):
        panels = []
        causal = make_keep(rec["causal_scores_log1p_sum_norm"], keep_ratio)
        comp = make_keep(rec[compare_key], keep_ratio)
        per = causal.size // 2
        for cam in [0, 1]:
            img = decode_image(rec, cam)
            panels.append(overlay_keep_compare(img, causal[cam * per:(cam + 1) * per], comp[cam * per:(cam + 1) * per], alpha))
        frame = np.concatenate(panels, axis=1)
        frame = add_bar(frame, [
            f"{rec['suite']} ep={rec['episode_index']} step={rec['step_index']} keep={keep_ratio:.2f}",
            f"red: causal-only keep | blue: {compare_name}-only keep | green: both keep | gray: both prune",
        ])
        writer.append_data(frame)
    writer.close()


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    records_by_suite = load_records(Path(args.label_dir), args.suites, args.num_episodes, args.max_frames_per_episode)
    cache = load_cache_for(Path(args.cache_dir), records_by_suite, args.max_cache_shards)

    rows = []
    stage_rows = []
    rng = np.random.default_rng(args.seed)
    for suite, records in records_by_suite.items():
        for rec in records:
            causal_scores = np.asarray(rec["causal_scores_log1p_sum_norm"], dtype=np.float32)
            cam_ids = cam_ids_for(causal_scores.size)
            per = causal_scores.size // 2
            row_base = {
                "suite": suite,
                "episode_index": int(rec["episode_index"]),
                "step_index": int(rec["step_index"]),
                "task_id": int(rec.get("task_id", -1)),
            }
            causal_mass_view0 = float(norm_sum(causal_scores)[:per].sum())
            stage_rows.append({**row_base, "causal_mass_view0": causal_mass_view0, "causal_mass_view1": 1.0 - causal_mass_view0})
            for name, key, _ in METHODS:
                s = np.asarray(rec[key], dtype=np.float32)
                row = {
                    **row_base,
                    "method": name,
                    "entropy_norm": entropy(s),
                    "gini": gini(s),
                    "top5pct_mass": top_concentration(s, 0.05),
                    "top10pct_mass": top_concentration(s, 0.10),
                    "spearman_vs_causal": 1.0 if name == "causal" else spearman(causal_scores, s),
                }
                for kr in args.keep_ratios:
                    row[f"topk_iou_keep{kr:.1f}_vs_causal"] = 1.0 if name == "causal" else iou(make_keep(causal_scores, kr), make_keep(s, kr))
                if key_of(rec) in cache:
                    feat = cache[key_of(rec)]["feat"]
                    for kr in args.keep_ratios:
                        mask = make_keep(s, kr)
                        mean_pair, mean_nn = selected_redundancy(feat, mask)
                        row[f"mean_pair_cos_keep{kr:.1f}"] = mean_pair
                        row[f"mean_nn_cos_keep{kr:.1f}"] = mean_nn
                rows.append(row)

    # CSV metrics.
    metrics_path = out / "score_separability_and_redundancy.csv"
    keys = sorted({k for r in rows for k in r})
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # Aggregate markdown.
    md = ["# Action-Causal Motivation Visualization Summary", ""]
    md.append("Lower entropy / higher Gini means a sharper token-importance distribution. Lower Top-K IoU vs causal means the signal selects different tokens.")
    md.append("")
    md.append("| method | entropy | gini | top5% mass | top10% mass | Spearman vs causal | IoU keep0.3 vs causal | NN cos keep0.3 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, _, _ in METHODS:
        sub = [r for r in rows if r["method"] == name]
        def avg(k):
            vals = [float(r[k]) for r in sub if k in r and not math.isnan(float(r[k]))]
            return sum(vals) / max(1, len(vals))
        md.append(
            f"| {name} | {avg('entropy_norm'):.3f} | {avg('gini'):.3f} | {avg('top5pct_mass'):.3f} | "
            f"{avg('top10pct_mass'):.3f} | {avg('spearman_vs_causal'):.3f} | "
            f"{avg('topk_iou_keep0.3_vs_causal'):.3f} | {avg('mean_nn_cos_keep0.3'):.3f} |"
        )

    # Stage/view mass plot.
    with (out / "view_mass_by_stage.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in stage_rows for k in r}))
        w.writeheader()
        w.writerows(stage_rows)
    for suite in args.suites:
        fig, ax = plt.subplots(figsize=(8, 3.2))
        for ep in sorted({r["episode_index"] for r in stage_rows if r["suite"] == suite})[: args.num_episodes]:
            sub = sorted([r for r in stage_rows if r["suite"] == suite and r["episode_index"] == ep], key=lambda r: r["step_index"])
            ax.plot([r["step_index"] for r in sub], [r["causal_mass_view0"] for r in sub], marker="o", label=f"ep{ep} view0")
        ax.axhline(0.5, color="gray", lw=1, ls="--")
        ax.set_ylim(0, 1)
        ax.set_xlabel("RLDS step")
        ax.set_ylabel("Causal mass in agent/global view")
        ax.set_title(f"Cross-view sensitivity mass changes over task stages: {suite}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"{suite}_view_mass_over_stage.png", dpi=160)
        plt.close(fig)

    # Representative heat sheets and videos.
    for suite, records in records_by_suite.items():
        if not records:
            continue
        chosen = records[:: max(1, len(records) // 6)][:6]
        for i, rec in enumerate(chosen):
            render_heat_contact(rec, out / "heatmaps" / f"{suite}_sample{i:02d}_ep{rec['episode_index']}_step{rec['step_index']}.png")
        # One episode-like sequence per suite.
        ep0 = int(records[0]["episode_index"])
        seq = [r for r in records if int(r["episode_index"]) == ep0]
        for compare_name, key in [("action_attn", "action_attention_scores"), ("text_attn", "text_attention_scores"), ("vl_semantic", "vl_semantic_attention_scores")]:
            write_compare_video(seq, key, compare_name, args.video_keep_ratio, out / "videos" / f"{suite}_causal_vs_{compare_name}_keep{args.video_keep_ratio:.1f}.mp4", args.fps, args.alpha)

    (out / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[done] metrics: {metrics_path}")
    print(f"[done] summary: {out / 'README.md'}")
    print(f"[done] heatmaps: {out / 'heatmaps'}")
    print(f"[done] videos: {out / 'videos'}")


if __name__ == "__main__":
    main()
