#!/usr/bin/env python3
"""Generate compact motivation figures for action-gradient token pruning.

The figure is designed to support the paper motivation:

    generic visual / language saliency can be misaligned with the visual
    evidence that action tokens actually need.

For each selected state, the script renders three panels:
  1. observation: global and wrist views;
  2. same-budget mask difference between a baseline score and action-gradient;
  3. action shift: MSE to the full-policy action chunk after pruning.

It can run in two modes:
  - screening mode: no VLA forward, uses labels only to select useful samples;
  - final mode: loads OpenVLA-OFT and computes full/causal/baseline actions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-openvla-action-gradient-misalignment")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.masks import make_cam_ids, topk_mask
from causal_pruning.common.openvla_pruning_model import OpenVLAPruningModel, checkpoint_for_suite
from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes


SCORE_KEYS = {
    "action_attention": "action_attention_scores",
    "text_attention": "text_attention_scores",
    "vl_semantic": "vl_semantic_attention_scores",
}


@dataclass
class Candidate:
    suite: str
    record: dict
    compare_name: str
    compare_key: str
    keep_ratio: float
    iou: float
    causal_only_mass: float
    compare_only_mass: float
    score: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", default="outputs/causal_pruning_v1_self_action_labels_full")
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--output_dir", default="outputs/action_causal_misalignment_motivation")
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--compare_methods", nargs="+", default=["action_attention", "text_attention", "vl_semantic"])
    p.add_argument("--keep_ratio", type=float, default=0.3)
    p.add_argument("--num_records_per_suite", type=int, default=256)
    p.add_argument("--num_candidates_per_method", type=int, default=16)
    p.add_argument("--num_final_samples", type=int, default=2)
    p.add_argument("--compute_action_shift", action="store_true")
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alpha", type=float, default=0.64)
    p.add_argument("--dpi", type=int, default=220)
    return p.parse_args()


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def decode_record_image(rec: dict, cam: int) -> np.ndarray:
    raw = rec.get("images", [None, None])[cam]
    if raw is None:
        raise ValueError("Label record does not contain saved image bytes.")
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode label image bytes.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def normalize_mass(scores: np.ndarray) -> np.ndarray:
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    scores = np.clip(scores, 0.0, None)
    total = float(scores.sum())
    if total <= 1e-12:
        return np.ones(scores.size, dtype=np.float32) / max(1, scores.size)
    return scores / total


def keep_mask(scores: np.ndarray, keep_ratio: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    return topk_mask(scores, keep_ratio, cam_ids=make_cam_ids(scores.size), per_camera=True).astype(bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    den = int(np.logical_or(a, b).sum())
    return float(np.logical_and(a, b).sum() / den) if den else 1.0


def sample_records(label_dir: Path, suite: str, max_records: int, rng: np.random.Generator) -> list[dict]:
    records = load_pickle(label_dir / f"gradient_labels_{suite}.pkl")
    usable = [r for r in records if r.get("images") is not None and "causal_scores_log1p_sum_norm" in r]
    if len(usable) <= max_records:
        return usable
    # Keep temporal coverage rather than pure random sampling.
    idx = np.linspace(0, len(usable) - 1, max_records).round().astype(int)
    jitter = rng.integers(-2, 3, size=idx.shape)
    idx = np.clip(idx + jitter, 0, len(usable) - 1)
    return [usable[int(i)] for i in idx]


def rank_candidates(args: argparse.Namespace) -> list[Candidate]:
    rng = np.random.default_rng(args.seed)
    out: list[Candidate] = []
    for suite in args.suites:
        for rec in sample_records(Path(args.label_dir), suite, args.num_records_per_suite, rng):
            causal_scores = np.asarray(rec["causal_scores_log1p_sum_norm"], dtype=np.float32)
            causal_keep = keep_mask(causal_scores, args.keep_ratio)
            causal_mass = normalize_mass(causal_scores)
            for name in args.compare_methods:
                key = SCORE_KEYS[name]
                if key not in rec:
                    continue
                comp_scores = np.asarray(rec[key], dtype=np.float32)
                comp_keep = keep_mask(comp_scores, args.keep_ratio)
                causal_only = causal_keep & ~comp_keep
                compare_only = comp_keep & ~causal_keep
                iou = mask_iou(causal_keep, comp_keep)
                causal_only_mass = float(causal_mass[causal_only].sum())
                compare_only_mass = float(causal_mass[compare_only].sum())
                # Prefer samples where baseline misses high sensitivity mass
                # and keeps tokens with lower sensitivity mass.
                score = (1.0 - iou) + 1.7 * causal_only_mass - 0.4 * compare_only_mass
                out.append(Candidate(suite, rec, name, key, args.keep_ratio, iou, causal_only_mass, compare_only_mass, score))
    out.sort(key=lambda c: c.score, reverse=True)
    # Balance methods so one saliency signal does not dominate the final figure.
    balanced: list[Candidate] = []
    counts = {m: 0 for m in args.compare_methods}
    for cand in out:
        if counts[cand.compare_name] < args.num_candidates_per_method:
            balanced.append(cand)
            counts[cand.compare_name] += 1
    return balanced


def grid_shape(n: int) -> tuple[int, int]:
    h = int(round(math.sqrt(max(1, n))))
    w = int(math.ceil(n / max(1, h)))
    if h * w < n:
        h += 1
    return h, w


def overlay_diff_single(image: np.ndarray, causal_keep: np.ndarray, comp_keep: np.ndarray, alpha: float) -> np.ndarray:
    """Overlay one camera's token mask difference.

    green outline: both kept; blue: action-gradient only; red: baseline only;
    gray: both pruned.
    """
    out = image.copy()
    h, w = out.shape[:2]
    n = int(causal_keep.size)
    gh, gw = grid_shape(n)
    colors = {
        "both_prune": np.array([64, 64, 64], dtype=np.float32),
        "causal_only": np.array([35, 112, 235], dtype=np.float32),
        "baseline_only": np.array([230, 62, 48], dtype=np.float32),
    }
    for idx in range(n):
        yy, xx = divmod(idx, gw)
        x0 = int(round(xx * w / gw))
        x1 = int(round((xx + 1) * w / gw))
        y0 = int(round(yy * h / gh))
        y1 = int(round((yy + 1) * h / gh))
        if x1 <= x0 or y1 <= y0:
            continue
        color = None
        if not causal_keep[idx] and not comp_keep[idx]:
            color = colors["both_prune"]
        elif causal_keep[idx] and not comp_keep[idx]:
            color = colors["causal_only"]
        elif comp_keep[idx] and not causal_keep[idx]:
            color = colors["baseline_only"]
        if color is not None:
            patch = out[y0:y1, x0:x1].astype(np.float32)
            out[y0:y1, x0:x1] = ((1.0 - alpha) * patch + alpha * color).astype(np.uint8)
        else:
            cv2.rectangle(out, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), (48, 190, 88), 1)
    return out


def combine_camera_panels(rec: dict, causal_keep: np.ndarray, comp_keep: np.ndarray, alpha: float) -> np.ndarray:
    per = causal_keep.size // 2
    panels = []
    for cam, title in [(0, "Global view"), (1, "Wrist view")]:
        img = decode_record_image(rec, cam)
        over = overlay_diff_single(img, causal_keep[cam * per : (cam + 1) * per], comp_keep[cam * per : (cam + 1) * per], alpha)
        over = cv2.resize(over, (320, 240), interpolation=cv2.INTER_AREA)
        cv2.putText(over, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(over, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 1, cv2.LINE_AA)
        panels.append(over)
    return np.concatenate(panels, axis=1)


def observation_panel(rec: dict) -> np.ndarray:
    panels = []
    for cam, title in [(0, "Global view"), (1, "Wrist view")]:
        img = cv2.resize(decode_record_image(rec, cam), (320, 240), interpolation=cv2.INTER_AREA)
        cv2.putText(img, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 1, cv2.LINE_AA)
        panels.append(img)
    return np.concatenate(panels, axis=1)


def find_payload(data_dir: str, suite: str, episode_index: int, step_index: int) -> dict:
    _, _, ds = iter_rlds_episodes(data_dir, suite)
    for i, ep in enumerate(ds):
        if i == episode_index:
            steps = list(ep["steps"])
            payload = extract_step_payload(steps[step_index])
            if payload is None:
                raise RuntimeError(f"Failed to decode RLDS payload for {suite} ep={episode_index} step={step_index}")
            return payload
    raise IndexError(f"Missing episode {episode_index} in {suite}")


def compute_action_shift(args: argparse.Namespace, candidates: list[Candidate]) -> dict[tuple, dict]:
    by_suite: dict[str, list[Candidate]] = {}
    for cand in candidates:
        by_suite.setdefault(cand.suite, []).append(cand)
    results: dict[tuple, dict] = {}
    for suite, suite_cands in by_suite.items():
        model = OpenVLAPruningModel(checkpoint_for_suite(suite, args.pretrained_checkpoint), suite=suite, device=args.device, dtype=args.dtype)
        for cand in suite_cands:
            rec = cand.record
            payload = find_payload(args.data_dir, suite, int(rec["episode_index"]), int(rec["step_index"]))
            prep = model.prepare(payload["images"], payload["instruction"], payload["state"])
            n = prep.n_vis
            full_action, _, _ = model.run_pruned(prep, np.ones(n, dtype=bool))
            causal_mask = keep_mask(np.asarray(rec["causal_scores_log1p_sum_norm"], np.float32), cand.keep_ratio)
            comp_mask = keep_mask(np.asarray(rec[cand.compare_key], np.float32), cand.keep_ratio)
            causal_action, causal_s, _ = model.run_pruned(prep, causal_mask)
            comp_action, comp_s, _ = model.run_pruned(prep, comp_mask)
            causal_mse = float(np.mean((causal_action - full_action) ** 2))
            comp_mse = float(np.mean((comp_action - full_action) ** 2))
            results[(suite, int(rec["episode_index"]), int(rec["step_index"]), cand.compare_name)] = {
                "full_action": full_action,
                "causal_action": causal_action,
                "compare_action": comp_action,
                "causal_mse": causal_mse,
                "compare_mse": comp_mse,
                "causal_forward_s": causal_s,
                "compare_forward_s": comp_s,
            }
        del model
    return results


def draw_action_panel(ax, cand: Candidate, action_info: dict | None):
    ax.set_title("Action shift", fontsize=12, weight="bold")
    if action_info is None:
        vals = [cand.compare_only_mass, cand.causal_only_mass]
        labels = [f"{cand.compare_name}\nkept low-sensitivity", "missed\nsensitivity mass"]
        colors = ["#e23b2e", "#2474d9"]
        ax.bar(labels, vals, color=colors, width=0.58)
        ax.set_ylabel("Causal mass proxy")
        ax.set_ylim(0, max(0.05, max(vals) * 1.25))
        ax.text(0.5, -0.22, "proxy only", ha="center", va="top", transform=ax.transAxes, fontsize=8)
        return
    vals = [action_info["compare_mse"], action_info["causal_mse"]]
    labels = [cand.compare_name.replace("_", "\n"), "action-\ncausal"]
    colors = ["#e23b2e", "#2474d9"]
    ax.bar(labels, vals, color=colors, width=0.58)
    ax.set_ylabel("MSE to full action")
    ax.set_ylim(0, max(vals) * 1.25 + 1e-8)
    ratio = vals[0] / max(vals[1], 1e-12)
    ax.text(0.5, 0.94, f"{ratio:.1f}x lower shift", transform=ax.transAxes, ha="center", va="top", fontsize=10, color="#203040")


def render_sample_figure(cand: Candidate, action_info: dict | None, out_path: Path, alpha: float, dpi: int):
    rec = cand.record
    causal_scores = np.asarray(rec["causal_scores_log1p_sum_norm"], np.float32)
    comp_scores = np.asarray(rec[cand.compare_key], np.float32)
    causal_keep = keep_mask(causal_scores, cand.keep_ratio)
    comp_keep = keep_mask(comp_scores, cand.keep_ratio)

    fig = plt.figure(figsize=(12.8, 3.45), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.18, 0.62], wspace=0.12)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(observation_panel(rec), aspect="auto")
    ax0.set_title("Observation", fontsize=12, weight="bold")
    ax0.axis("off")

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(combine_camera_panels(rec, causal_keep, comp_keep, alpha), aspect="auto")
    ax1.set_title("Same-budget mask difference", fontsize=12, weight="bold")
    ax1.axis("off")
    ax1.text(0.02, 0.04, "blue: action-gradient only", transform=ax1.transAxes, fontsize=8.5, color="#0b4fb3",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, boxstyle="round,pad=0.18"))
    ax1.text(0.48, 0.04, "red: baseline only", transform=ax1.transAxes, fontsize=8.5, color="#b51f1a",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, boxstyle="round,pad=0.18"))

    ax2 = fig.add_subplot(gs[0, 2])
    draw_action_panel(ax2, cand, action_info)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(axis="x", labelsize=9)
    ax2.tick_params(axis="y", labelsize=8)

    title = f"{cand.suite} | ep {int(rec['episode_index'])}, step {int(rec['step_index'])} | keep {cand.keep_ratio:.1f} | baseline: {cand.compare_name}"
    fig.suptitle(title, fontsize=13, weight="bold", y=1.01)
    fig.subplots_adjust(bottom=0.05, top=0.86)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def render_overview(sample_paths: list[Path], out_path: Path, dpi: int):
    imgs = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in sample_paths if cv2.imread(str(p)) is not None]
    if not imgs:
        return
    widths = [im.shape[1] for im in imgs]
    target_w = min(widths)
    resized = []
    for im in imgs:
        h, w = im.shape[:2]
        new_h = int(round(h * target_w / w))
        resized.append(cv2.resize(im, (target_w, new_h), interpolation=cv2.INTER_AREA))
    canvas = np.concatenate(resized, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(out_path, canvas)


def write_csv(candidates: Iterable[Candidate], action_results: dict[tuple, dict], out_path: Path):
    rows = []
    for cand in candidates:
        rec = cand.record
        key = (cand.suite, int(rec["episode_index"]), int(rec["step_index"]), cand.compare_name)
        act = action_results.get(key, {})
        rows.append({
            "suite": cand.suite,
            "episode_index": int(rec["episode_index"]),
            "step_index": int(rec["step_index"]),
            "task_id": int(rec.get("task_id", -1)),
            "compare_method": cand.compare_name,
            "keep_ratio": cand.keep_ratio,
            "topk_iou": cand.iou,
            "causal_only_mass": cand.causal_only_mass,
            "baseline_only_causal_mass": cand.compare_only_mass,
            "candidate_score": cand.score,
            "baseline_action_mse": act.get("compare_mse", ""),
            "causal_action_mse": act.get("causal_mse", ""),
            "mse_ratio_baseline_over_causal": (
                act.get("compare_mse", 0.0) / max(act.get("causal_mse", 0.0), 1e-12)
                if act
                else ""
            ),
        })
    keys = list(rows[0].keys()) if rows else []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def write_readme(args: argparse.Namespace, selected: list[Candidate], out_dir: Path):
    lines = [
        "# Action-Causal Misalignment Motivation Figure",
        "",
        "This directory contains candidate paper figures showing that generic token saliency can be misaligned with action-token sensitivity.",
        "",
        "Panel design:",
        "- Observation: global and wrist images.",
        "- Same-budget mask difference: green=both keep, gray=both prune, blue=action-gradient only, red=baseline only.",
        "- Action shift: MSE to full-policy action chunk when `--compute_action_shift` is enabled.",
        "",
        f"keep_ratio: `{args.keep_ratio}`",
        f"computed action shift: `{bool(args.compute_action_shift)}`",
        "",
        "Selected samples:",
        "",
        "| rank | suite | episode | step | compare | top-k IoU | causal-only mass |",
        "|---:|---|---:|---:|---|---:|---:|",
    ]
    for i, cand in enumerate(selected, start=1):
        r = cand.record
        lines.append(
            f"| {i} | {cand.suite} | {int(r['episode_index'])} | {int(r['step_index'])} | "
            f"{cand.compare_name} | {cand.iou:.3f} | {cand.causal_only_mass:.3f} |"
        )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = rank_candidates(args)
    selected = []
    seen_states = set()
    for cand in candidates:
        state_key = (cand.suite, int(cand.record["episode_index"]), int(cand.record["step_index"]))
        if state_key in seen_states:
            continue
        selected.append(cand)
        seen_states.add(state_key)
        if len(selected) >= args.num_final_samples:
            break
    if len(selected) < args.num_final_samples:
        selected = candidates[: args.num_final_samples]
    if not selected:
        raise RuntimeError("No suitable samples found. Check label_dir and score keys.")

    action_results = {}
    if args.compute_action_shift:
        action_results = compute_action_shift(args, selected)

    sample_paths = []
    for i, cand in enumerate(selected, start=1):
        rec = cand.record
        key = (cand.suite, int(rec["episode_index"]), int(rec["step_index"]), cand.compare_name)
        path = out_dir / "figures" / (
            f"sample{i:02d}_{cand.suite}_ep{int(rec['episode_index']):04d}_"
            f"step{int(rec['step_index']):04d}_{cand.compare_name}_keep{cand.keep_ratio:.1f}.png"
        )
        render_sample_figure(cand, action_results.get(key), path, args.alpha, args.dpi)
        sample_paths.append(path)

    render_overview(sample_paths, out_dir / "action_causal_misalignment_overview.png", args.dpi)
    write_csv(candidates, action_results, out_dir / "candidate_metrics.csv")
    write_readme(args, selected, out_dir)
    manifest = {
        "output_dir": str(out_dir),
        "figures": [str(p) for p in sample_paths],
        "overview": str(out_dir / "action_causal_misalignment_overview.png"),
        "candidate_metrics": str(out_dir / "candidate_metrics.csv"),
        "compute_action_shift": bool(args.compute_action_shift),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
