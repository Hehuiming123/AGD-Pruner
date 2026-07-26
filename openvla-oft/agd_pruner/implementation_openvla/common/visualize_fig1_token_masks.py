#!/usr/bin/env python3
"""Generate Fig.1: 2x4 token mask comparison grid (Global+Wrist) x (Orig+Sem+Act+Ours).

Loads full-label pickle files that contain JPEG images and all score types.
At 90% pruning (keep 10%), shows retained-token patch overlays.
"""

from __future__ import annotations

import argparse, math, os, pickle, sys
from pathlib import Path
from typing import List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-fig1")

import cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from causal_pruning.common.masks import grid_shape


# ── utilities ──────────────────────────────────────────────────────────
def per_camera_topk_mask(scores: np.ndarray, keep_ratio: float) -> np.ndarray:
    """Per-camera top-K binary mask."""
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    n = scores.size
    per = n // 2
    mask = np.zeros(n, dtype=bool)
    for start in [0, per]:
        local = scores[start:start + per]
        k = max(1, int(round(per * keep_ratio)))
        idx = np.argpartition(-local, k - 1)[:k]
        mask[start + idx] = True
    return mask


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / union if union > 0 else 0.0


def decode_image(rec: dict, cam: int) -> np.ndarray:
    raw = rec["images"][cam]
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple,
                 alpha: float = 0.42, darken_bg: float = 0.50) -> np.ndarray:
    """Overlay retained-token patches. Darken unretained regions."""
    h, w = image.shape[:2]
    n = mask.size
    gh, gw = grid_shape(n)
    out = image.astype(np.float32).copy()

    # darken unretained regions
    darken = np.ones((h, w), dtype=np.float32)
    for idx in range(n):
        if mask[idx]:
            continue
        y, x = divmod(idx, gw)
        x0 = int(round(x * w / gw)); x1 = int(round((x + 1) * w / gw))
        y0 = int(round(y * h / gh)); y1 = int(round((y + 1) * h / gh))
        darken[y0:y1, x0:x1] = darken_bg
    out = out * darken[..., None]

    # overlay retained patches with thin grid lines
    c = np.array(color, dtype=np.float32)
    for idx in range(n):
        if not mask[idx]:
            continue
        y, x = divmod(idx, gw)
        x0 = int(round(x * w / gw)); x1 = int(round((x + 1) * w / gw))
        y0 = int(round(y * h / gh)); y1 = int(round((y + 1) * h / gh))
        out[y0:y1, x0:x1] = (1 - alpha) * out[y0:y1, x0:x1] + alpha * c
        cv2.rectangle(out.astype(np.uint8), (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)),
                      (255, 255, 255), 1)
    return np.clip(out, 0, 255).astype(np.uint8)


def load_labels(pkl_paths: List[str]) -> list:
    records = []
    for p in pkl_paths:
        with open(p, "rb") as f:
            data = pickle.load(f)
        records.extend(data)
    return records


def find_best(records: list, keep_ratio: float = 0.10, top_n: int = 30) -> list:
    """Score all records and return top-N candidates."""
    grip_kw = ["pick", "grasp", "place", "put", "push", "close", "open"]
    out = []
    for i, rec in enumerate(records):
        causal = np.asarray(rec.get("causal_scores_log1p_sum_norm", []), dtype=np.float32)
        act = np.asarray(rec.get("action_attention_scores", []), dtype=np.float32)
        sem = np.asarray(rec.get("vl_semantic_attention_scores", []), dtype=np.float32)
        if causal.size < 512 or act.size < 512 or sem.size < 512:
            continue
        imgs = rec.get("images", [])
        if len(imgs) < 2 or imgs[0] is None or imgs[1] is None:
            continue
        mc = per_camera_topk_mask(causal, keep_ratio)
        ma = per_camera_topk_mask(act, keep_ratio)
        ms = per_camera_topk_mask(sem, keep_ratio)
        iou_ca = iou(mc, ma)
        iou_cs = iou(mc, ms)
        instr = str(rec.get("instruction", ""))
        bonus = sum(1.0 for kw in grip_kw if kw in instr.lower())
        score = (1.0 - iou_ca) * 3.0 + (1.0 - iou_cs) * 3.0 + bonus * 0.5
        out.append(dict(idx=i, score=score, iou_ca=iou_ca, iou_cs=iou_cs,
                        mc=mc, ma=ma, ms=ms, instr=instr, rec=rec))
    out.sort(key=lambda x: -x["score"])
    return out[:top_n]


def make_figure(best: dict, keep_ratio: float, output_path: str):
    rec = best["rec"]
    mc, ma, ms = best["mc"], best["ma"], best["ms"]
    prune_pct = int((1 - keep_ratio) * 100)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.6), dpi=200)
    fig.patch.set_facecolor("white")

    col_titles = ["Original", "Semantic Attn", "Action Attn", "Ours"]
    row_labels = ["Global View", "Wrist View"]
    colors = {"semantic": (80, 160, 255), "action": (255, 170, 60), "ours": (60, 195, 140)}

    per = mc.size // 2
    masks = {"semantic": ms, "action": ma, "ours": mc}

    for cam in [0, 1]:
        img = decode_image(rec, cam)
        sl = slice(cam * per, (cam + 1) * per)

        axes[cam, 0].imshow(img)
        axes[cam, 1].imshow(overlay_mask(img, masks["semantic"][sl], colors["semantic"]))
        axes[cam, 2].imshow(overlay_mask(img, masks["action"][sl], colors["action"]))
        axes[cam, 3].imshow(overlay_mask(img, masks["ours"][sl], colors["ours"]))

    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#cccccc")

    for r, label in enumerate(row_labels):
        axes[r, 0].set_ylabel(label, fontsize=10, fontweight="bold", labelpad=6)
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontweight="bold", fontsize=10, pad=6)

    fig.suptitle(f"Retained Token Masks at {prune_pct}% Pruning (Keep {int(keep_ratio*100)}%)",
                 fontsize=11, fontweight="bold", y=1.005)

    # compact legend below
    from matplotlib.patches import Patch
    leg = fig.add_axes([0.18, 0.005, 0.64, 0.025]); leg.set_xticks([]); leg.set_yticks([])
    leg.set_frame_on(False)
    leg.legend(handles=[
        Patch(facecolor=np.array(colors["semantic"]) / 255, alpha=0.7, label="Semantic Attn"),
        Patch(facecolor=np.array(colors["action"]) / 255, alpha=0.7, label="Action Attn"),
        Patch(facecolor=np.array(colors["ours"]) / 255, alpha=0.7, label="Ours (Action-Causal)"),
    ], loc="center", ncol=3, fontsize=7.5, frameon=False)

    instr = str(rec.get("instruction", ""))
    if instr:
        fig.text(0.5, 0.025, f'Task: "{instr}"', ha="center", fontsize=7.5, style="italic", color="#555555")

    plt.subplots_adjust(left=0.04, right=0.98, top=0.93, bottom=0.08, wspace=0.04, hspace=0.06)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"Saved → {output_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", default="./outputs/causal_pruning_v1_self_action_labels_full")
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--output", default="outputs/fig1_token_masks.png")
    p.add_argument("--keep_ratio", type=float, default=0.10)
    p.add_argument("--top_n", type=int, default=30)
    p.add_argument("--pick", type=int, default=0, help="Which ranked candidate to use")
    args = p.parse_args()

    pkls = [f"{args.label_dir}/gradient_labels_{s}.pkl" for s in args.suites]
    print(f"Loading {len(pkls)} label files ...")
    records = load_labels(pkls)
    print(f"Total records: {len(records)}")

    print(f"Scoring (keep={args.keep_ratio}) ...")
    candidates = find_best(records, args.keep_ratio, args.top_n)
    print(f"\nTop candidates:")
    for i, c in enumerate(candidates[:8]):
        print(f"  #{i}: score={c['score']:.1f} IoU(sem)={c['iou_cs']:.3f} IoU(act)={c['iou_ca']:.3f} | "
              f"suite={c['rec'].get('suite','?')} ep={c['rec'].get('episode_index','?')} "
              f"step={c['rec'].get('step_index','?')} | {c['instr'][:55]}")

    if args.pick >= len(candidates):
        print(f"ERROR: pick {args.pick} >= {len(candidates)}"); sys.exit(1)
    best = candidates[args.pick]
    print(f"\n→ Using #{args.pick}: score={best['score']:.1f}")
    make_figure(best, args.keep_ratio, args.output)


if __name__ == "__main__":
    main()
