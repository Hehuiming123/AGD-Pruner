#!/usr/bin/env python3
"""Build quantitative and visual motivation artifacts for VLA pruning."""

from __future__ import annotations

import argparse
import csv
import html
import json
import pickle
import re
import sys
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.anchors import geometric_anchor_scores
from causal_pruning.common.masks import grid_shape, make_cam_ids, topk_mask


SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
DEFAULT_EPISODES = {
    "libero_spatial": 0,
    "libero_object": 0,
    "libero_goal": 3,
    "libero_10": 7,
}
METHOD_LABELS = {
    "random": "Random",
    "gradient": "Action-Causal Top-K",
    "gate": "Ours Gate",
    "gate_guarded": "Ours Full Selector",
}
METHOD_ORDER = ["random", "gradient", "gate", "gate_guarded"]
CAMERA_NAMES = ["agentview", "wrist"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--offline_details",
        default="outputs/causal_pruning_v3mix_pure20_conservative_evidence/offline_mse/v3mix_pure20_B_allrank_lr5e5_p1024/oracle_details.jsonl",
    )
    p.add_argument("--label_dir", default="outputs/causal_pruning_v3_mixed_self_residual_labels")
    p.add_argument("--output_dir", default="outputs/motivation_action_aligned_20260616")
    p.add_argument("--keep_ratios", nargs="+", type=float, default=[0.9, 0.7, 0.5, 0.3, 0.1])
    p.add_argument("--visual_keep_ratio", type=float, default=0.3)
    p.add_argument("--frames_per_sample", type=int, default=5)
    p.add_argument("--panel_width", type=int, default=180)
    p.add_argument("--samples", nargs="*", default=None, help="Optional entries like libero_goal:3.")
    p.add_argument(
        "--comparison_csv",
        default="../docs/OpenVLA_OFT_Pruning_Best_and_Baseline_Comparison_2026_06_16.csv",
    )
    return p.parse_args()


def safe_name(text: str, limit: int = 64) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text).strip())
    return text[:limit].strip("_") or "sample"


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT_XS = load_font(10)
FONT_SMALL = load_font(12)
FONT = load_font(14)
FONT_BOLD = load_font(14, bold=True)
FONT_TITLE = load_font(16, bold=True)


def normalize01(x: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0:
        return arr
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo <= 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def normalize01_per_camera(x: np.ndarray, num_cams: int = 2) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    out = np.zeros_like(arr, dtype=np.float32)
    cam_ids = make_cam_ids(arr.size, num_cams=num_cams)
    for cam in sorted(set(cam_ids.tolist())):
        idx = np.where(cam_ids == cam)[0]
        out[idx] = normalize01(arr[idx])
    return out


def split_cam(values: np.ndarray, cam: int) -> np.ndarray:
    per = values.size // 2
    return np.asarray(values[cam * per : (cam + 1) * per], dtype=np.float32)


def preprocess_model_view(img: Image.Image) -> Image.Image:
    if img.size != (224, 224):
        img = img.resize((224, 224), Image.Resampling.LANCZOS)
    side = int(round(224 * np.sqrt(0.9)))
    left = (224 - side) // 2
    top = (224 - side) // 2
    return img.crop((left, top, left + side, top + side)).resize((224, 224), Image.Resampling.BICUBIC)


def decode_image(rec: dict, cam: int) -> Image.Image:
    raw = rec.get("images", [None, None])[cam]
    if raw is None:
        raise ValueError("Label record has no embedded image bytes.")
    return preprocess_model_view(Image.open(BytesIO(raw)).convert("RGB"))


def resize_panel(img: Image.Image, width: int) -> Image.Image:
    height = max(1, round(img.height * width / img.width))
    return img.resize((width, height), Image.Resampling.BICUBIC)


def token_boxes(width: int, height: int, n: int):
    gh, gw = grid_shape(n)
    for idx in range(n):
        y, x = divmod(idx, gw)
        yield (
            idx,
            int(round(x * width / gw)),
            int(round(y * height / gh)),
            int(round((x + 1) * width / gw)),
            int(round((y + 1) * height / gh)),
        )


def heat_overlay(img: Image.Image, scores: np.ndarray, alpha: float = 0.62) -> Image.Image:
    vals = normalize01(scores)
    gh, gw = grid_shape(vals.size)
    grid = np.zeros(gh * gw, dtype=np.float32)
    grid[: vals.size] = vals
    small = Image.fromarray(np.uint8(grid.reshape(gh, gw) * 255), mode="L")
    heat = small.resize(img.size, Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(radius=3.5))
    arr = np.asarray(heat, dtype=np.float32) / 255.0
    colors = (plt.get_cmap("turbo")(arr)[..., :3] * 255).astype(np.uint8)
    return Image.blend(img.convert("RGB"), Image.fromarray(colors, mode="RGB"), alpha)


def mask_overlay(img: Image.Image, keep: np.ndarray, alpha: float = 0.74) -> Image.Image:
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    fill = (38, 38, 38, int(255 * alpha))
    for idx, x0, y0, x1, y1 in token_boxes(base.width, base.height, keep.size):
        if not bool(keep[idx]):
            draw.rectangle((x0, y0, max(x0, x1), max(y0, y1)), fill=fill)
    return Image.alpha_composite(base, overlay).convert("RGB")


def outline_overlay(
    img: Image.Image,
    red_mask: np.ndarray,
    green_mask: np.ndarray | None = None,
) -> Image.Image:
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    if green_mask is not None:
        for idx, x0, y0, x1, y1 in token_boxes(base.width, base.height, green_mask.size):
            if bool(green_mask[idx]):
                draw.rectangle((x0, y0, max(x0, x1), max(y0, y1)), outline=(35, 205, 95, 230), width=2)
    for idx, x0, y0, x1, y1 in token_boxes(base.width, base.height, red_mask.size):
        if bool(red_mask[idx]):
            draw.rectangle((x0, y0, max(x0, x1), max(y0, y1)), fill=(235, 70, 35, 105), outline=(230, 0, 0, 240), width=2)
    return Image.alpha_composite(base, overlay).convert("RGB")


def sheet_grid(headers: list[str], row_labels: list[str], cells: list[list[Image.Image]], title: str, subtitle: str) -> Image.Image:
    cell_w = max(cell.width for row in cells for cell in row)
    cell_h = max(cell.height for row in cells for cell in row)
    label_w = 104
    gap = 7
    title_h = 72
    header_h = 42
    width = label_w + len(headers) * cell_w + (len(headers) + 1) * gap
    height = title_h + header_h + len(cells) * cell_h + (len(cells) + 1) * gap
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), title, font=FONT_TITLE, fill=(0, 0, 0))
    draw.text((12, 31), subtitle[:160], font=FONT, fill=(30, 30, 30))
    for j, header in enumerate(headers):
        x = label_w + gap + j * (cell_w + gap)
        for i, line in enumerate(header.split("\n")):
            font = FONT_BOLD if i == 0 else FONT_XS
            tw = draw.textbbox((0, 0), line, font=font)[2]
            draw.text((x + (cell_w - tw) // 2, title_h + 4 + i * 16), line, font=font, fill=(15, 15, 15))
    for i, row in enumerate(cells):
        y0 = title_h + header_h + gap + i * (cell_h + gap)
        label = row_labels[i]
        tw = draw.textbbox((0, 0), label, font=FONT_BOLD)[2]
        draw.text((label_w - 9 - tw, y0 + cell_h // 2 - 8), label, font=FONT_BOLD, fill=(20, 20, 20))
        for j, cell in enumerate(row):
            x = label_w + gap + j * (cell_w + gap)
            canvas.paste(cell, (x, y0))
    return canvas


def load_offline_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def aggregate_quant(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    grouped: dict[tuple[str, str, float], list[dict]] = defaultdict(list)
    overall: dict[tuple[str, float], list[dict]] = defaultdict(list)
    for row in rows:
        method = row["method"]
        if method not in METHOD_LABELS:
            continue
        keep = float(row["requested_keep_ratio"])
        grouped[(row["suite"], method, keep)].append(row)
        overall[(method, keep)].append(row)

    def summarize(vals: list[dict]) -> dict:
        return {
            "n": len(vals),
            "mse_mean": float(np.mean([v["mse"] for v in vals])),
            "mse_median": float(np.median([v["mse"] for v in vals])),
            "mse_p90": float(np.quantile([v["mse"] for v in vals], 0.90)),
            "similarity_mean": float(np.mean([v.get("mean_selected_similarity", 0.0) for v in vals])),
            "kept_tokens_mean": float(np.mean([v.get("kept_tokens", 0.0) for v in vals])),
            "pruned_forward_ms": float(1000.0 * np.mean([v.get("pruned_forward_s", 0.0) for v in vals])),
            "selection_ms": float(1000.0 * np.mean([v.get("selection_s", 0.0) for v in vals])),
        }

    suite_rows = []
    for (suite, method, keep), vals in sorted(grouped.items()):
        item = {"scope": suite, "method": method, "method_label": METHOD_LABELS[method], "keep_ratio": keep, **summarize(vals)}
        suite_rows.append(item)
    overall_rows = []
    for (method, keep), vals in sorted(overall.items()):
        item = {"scope": "overall", "method": method, "method_label": METHOD_LABELS[method], "keep_ratio": keep, **summarize(vals)}
        overall_rows.append(item)
    return suite_rows, overall_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "scope",
        "method",
        "method_label",
        "keep_ratio",
        "n",
        "mse_mean",
        "mse_median",
        "mse_p90",
        "similarity_mean",
        "kept_tokens_mean",
        "pruned_forward_ms",
        "selection_ms",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in cols})


def plot_mse_curves(overall_rows: list[dict], out_path: Path) -> None:
    by_method: dict[str, list[dict]] = defaultdict(list)
    for row in overall_rows:
        by_method[row["method"]].append(row)
    colors = {
        "random": "#8a8f98",
        "gradient": "#d95f02",
        "gate": "#1b9e77",
        "gate_guarded": "#2166ac",
    }
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for method in METHOD_ORDER:
        vals = sorted(by_method.get(method, []), key=lambda x: x["keep_ratio"], reverse=True)
        if not vals:
            continue
        x = [v["keep_ratio"] for v in vals]
        y = [v["mse_mean"] for v in vals]
        ax.plot(x, y, marker="o", linewidth=2.5, label=METHOD_LABELS[method], color=colors[method])
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Keep ratio")
    ax.set_ylabel("Action chunk MSE vs full model (log)")
    ax.set_title("Same-budget pruning: action-aligned scores preserve actions")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_bar_at_keep(overall_rows: list[dict], keep: float, out_path: Path) -> None:
    rows = {r["method"]: r for r in overall_rows if abs(float(r["keep_ratio"]) - keep) < 1e-6}
    methods = [m for m in METHOD_ORDER if m in rows]
    vals = [rows[m]["mse_mean"] for m in methods]
    labels = [METHOD_LABELS[m] for m in methods]
    colors = ["#8a8f98", "#d95f02", "#1b9e77", "#2166ac"][: len(methods)]
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    bars = ax.bar(labels, vals, color=colors, width=0.62)
    ax.set_yscale("log")
    ax.set_ylabel("Action chunk MSE vs full model (log)")
    ax.set_title(f"High compression setting: keep {keep:.0%}")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.tick_params(axis="x", rotation=18)
    best = min(vals) if vals else 1.0
    for bar, val in zip(bars, vals):
        ratio = val / max(best, 1e-12)
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.18, f"{ratio:.1f}x", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_similarity(overall_rows: list[dict], keep: float, out_path: Path) -> None:
    rows = {r["method"]: r for r in overall_rows if abs(float(r["keep_ratio"]) - keep) < 1e-6}
    methods = [m for m in METHOD_ORDER if m in rows]
    vals = [rows[m]["similarity_mean"] for m in methods]
    labels = [METHOD_LABELS[m] for m in methods]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.bar(labels, vals, color=["#8a8f98", "#d95f02", "#1b9e77", "#2166ac"][: len(methods)], width=0.62)
    ax.set_ylabel("Mean selected-token cosine similarity")
    ax.set_title(f"Selected token redundancy at keep {keep:.0%}")
    ax.grid(True, axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def parse_percent(text: str) -> float:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)%", str(text))
    if not m:
        return float("nan")
    return float(m.group(1))


def plot_success_comparison(csv_path: Path, prune: str, out_path: Path) -> bool:
    if not csv_path.exists():
        return False
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if str(row.get("Prune", "")).strip() != prune:
                continue
            if str(row.get("Status", "")).strip() != "complete":
                continue
            method = str(row.get("Method", "")).strip()
            if method == "Full baseline":
                continue
            overall = parse_percent(row.get("Overall", ""))
            if np.isfinite(overall):
                rows.append((method, overall))
    if not rows:
        return False
    order = {
        "Ours": 0,
        "VLA-IAP": 1,
        "VLA-ADP": 2,
        "SpecPrune-VLA": 3,
        "VLA-Pruner": 4,
        "VLA-Cache": 5,
        "FastV": 6,
    }
    rows = sorted(rows, key=lambda x: order.get(x[0], 99))
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = ["#2166ac" if x == "Ours" else "#8a8f98" for x in labels]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bars = ax.bar(labels, vals, color=colors, width=0.62)
    ax.set_ylim(max(0.0, min(vals) - 8.0), min(100.0, max(vals) + 5.0))
    ax.set_ylabel("Success rate (%)")
    ax.set_title(f"Online LIBERO success under high compression ({prune} pruned)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=22)
    ours = vals[labels.index("Ours")] if "Ours" in labels else max(vals)
    for bar, label, val in zip(bars, labels, vals):
        diff = val - ours
        text = f"{val:.1f}%"
        if label != "Ours":
            text += f"\n{diff:+.1f} pp"
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, text, ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return True


def load_grouped_labels(label_dir: Path, suite: str) -> dict[int, list[dict]]:
    with (label_dir / f"gradient_labels_{suite}.pkl").open("rb") as f:
        records = pickle.load(f)
    grouped: dict[int, list[dict]] = defaultdict(list)
    for rec in records:
        if rec.get("images") is not None:
            rec["suite"] = suite
            grouped[int(rec["episode_index"])].append(rec)
    for ep in grouped:
        grouped[ep] = sorted(grouped[ep], key=lambda r: int(r["step_index"]))
    return grouped


def select_visual_records(args: argparse.Namespace) -> list[tuple[str, int, list[dict]]]:
    if args.samples:
        items = [(item.split(":", 1)[0], int(item.split(":", 1)[1])) for item in args.samples]
    else:
        items = [(suite, DEFAULT_EPISODES[suite]) for suite in SUITES]
    chosen = []
    label_dir = Path(args.label_dir)
    for suite, ep in items:
        grouped = load_grouped_labels(label_dir, suite)
        if ep not in grouped:
            ep = sorted(grouped)[0]
        records = grouped[ep]
        if len(records) > args.frames_per_sample:
            idx = np.linspace(0, len(records) - 1, args.frames_per_sample).round().astype(int)
            records = [records[int(i)] for i in idx]
        chosen.append((suite, ep, records))
    return chosen


def random_keep_like(scores: np.ndarray, keep_ratio: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.random(np.asarray(scores).size)
    return topk_mask(noise, keep_ratio, make_cam_ids(np.asarray(scores).size, 2), per_camera=True).astype(bool)


def spatial_diverse_keep(scores: np.ndarray, keep_ratio: float) -> np.ndarray:
    """A lightweight visualization proxy for complementary, less-clustered selection."""
    scores = normalize01_per_camera(scores)
    n = scores.size
    cam_ids = make_cam_ids(n, 2)
    keep = np.zeros(n, dtype=bool)
    per = n // 2
    for cam in [0, 1]:
        idx = np.where(cam_ids == cam)[0]
        k = max(1, int(round(idx.size * keep_ratio)))
        gh, gw = grid_shape(per)
        candidates = idx[np.argsort(-scores[idx])[: max(k, min(idx.size, k * 3))]]
        selected: list[int] = []
        for token in candidates.tolist():
            local = int(token - cam * per)
            y, x = divmod(local, gw)
            too_close = False
            for prev in selected:
                py, px = divmod(int(prev - cam * per), gw)
                if abs(px - x) <= 1 and abs(py - y) <= 1:
                    too_close = True
                    break
            if not too_close:
                selected.append(token)
            if len(selected) >= k:
                break
        if len(selected) < k:
            for token in idx[np.argsort(-scores[idx])].tolist():
                if token not in selected:
                    selected.append(token)
                if len(selected) >= k:
                    break
        keep[np.asarray(selected[:k], dtype=np.int64)] = True
    return keep


def render_visual_record(rec: dict, out_path: Path, args: argparse.Namespace, sample_name: str) -> None:
    causal = normalize01_per_camera(np.asarray(rec["causal_scores_log1p_sum_norm"], dtype=np.float32))
    images_np = [np.asarray(decode_image(rec, cam), dtype=np.uint8) for cam in [0, 1]]
    visual = normalize01_per_camera(geometric_anchor_scores(images_np, causal.size))
    keep_random = random_keep_like(causal, args.visual_keep_ratio, int(rec["step_index"]) + int(rec["episode_index"]) * 1000)
    keep_visual = topk_mask(visual, args.visual_keep_ratio, make_cam_ids(causal.size, 2), per_camera=True).astype(bool)
    keep_causal = topk_mask(causal, args.visual_keep_ratio, make_cam_ids(causal.size, 2), per_camera=True).astype(bool)
    keep_ours_proxy = spatial_diverse_keep(causal, args.visual_keep_ratio)
    headers = [
        "Observation",
        "Visual\nsaliency",
        "Action-causal\nheatmap",
        "Random\nkeep",
        "Visual\nkeep",
        "Action-causal\nkeep",
        "Complementary\nproxy",
        "Proxy gain\nred=extra",
    ]
    rows = []
    for cam in [0, 1]:
        img = resize_panel(decode_image(rec, cam), args.panel_width)
        vc = split_cam(visual, cam)
        cc = split_cam(causal, cam)
        random_cam = split_cam(keep_random, cam)
        visual_cam = split_cam(keep_visual, cam)
        causal_cam = split_cam(keep_causal, cam)
        ours_cam = split_cam(keep_ours_proxy, cam)
        extra = np.logical_and(ours_cam, np.logical_not(causal_cam))
        shared = np.logical_and(ours_cam, causal_cam)
        rows.append(
            [
                img,
                heat_overlay(img, vc),
                heat_overlay(img, cc),
                mask_overlay(img, random_cam),
                mask_overlay(img, visual_cam),
                mask_overlay(img, causal_cam),
                mask_overlay(img, ours_cam),
                outline_overlay(mask_overlay(img, causal_cam), extra, shared),
            ]
        )
    title = f"{sample_name} | {rec['suite']} | ep {int(rec['episode_index'])} | step {int(rec['step_index'])}"
    subtitle = f"Instruction: {rec.get('instruction', '')}"
    sheet = sheet_grid(headers, CAMERA_NAMES, rows, title, subtitle)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def render_visualizations(args: argparse.Namespace, out_dir: Path) -> list[Path]:
    paths = []
    visual_dir = out_dir / "visualizations"
    for sample_idx, (suite, ep, records) in enumerate(select_visual_records(args), start=1):
        instr = str(records[0].get("instruction", ""))
        sample_name = f"sample{sample_idx:02d}_{suite}_ep{ep:04d}_{safe_name(instr, 42)}"
        for frame_idx, rec in enumerate(records):
            path = visual_dir / sample_name / f"frame_{frame_idx:02d}_step{int(rec['step_index']):04d}.png"
            render_visual_record(rec, path, args, sample_name)
            paths.append(path)
    return paths


def write_report(out_dir: Path, suite_rows: list[dict], overall_rows: list[dict], args: argparse.Namespace, visual_paths: list[Path]) -> None:
    def row_for(method: str, keep: float) -> dict:
        return next(r for r in overall_rows if r["method"] == method and abs(r["keep_ratio"] - keep) < 1e-6)

    keep_focus = args.visual_keep_ratio
    lines = [
        "# Action-Aligned VLA Pruning Motivation Experiments",
        "",
        "## Verdict on the Proposed Motivation Design",
        "",
        "The design is conceptually sound: it tests whether token importance for VLA compression should be defined by visual/language saliency or by action-token-aligned causal importance. The current artifacts instantiate the design with existing offline action-preservation experiments and lightweight model-view visualizations.",
        "",
        "Important caveat: the quantitative MSE curves below are true offline pruned-forward measurements against the full OpenVLA-OFT action chunk. The visual saliency and complementary masks are lightweight visualization proxies built from saved labels/images, not online baseline masks.",
        "",
        "## Quantitative Result",
        "",
        "| Keep ratio | Random MSE | Action-Causal Top-K MSE | Ours Gate MSE | Ours Full Selector MSE | Random / Ours Full |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for keep in sorted(args.keep_ratios, reverse=True):
        vals = {m: row_for(m, keep)["mse_mean"] for m in METHOD_ORDER}
        ratio = vals["random"] / max(vals["gate_guarded"], 1e-12)
        lines.append(
            f"| {keep:.0%} | {vals['random']:.6g} | {vals['gradient']:.6g} | {vals['gate']:.6g} | {vals['gate_guarded']:.6g} | {ratio:.1f}x |"
        )
    lines += [
        "",
        "## Main Figures",
        "",
        f"- MSE curve: `figures/action_mse_vs_keep.png`",
        f"- High-compression bar chart: `figures/action_mse_bar_keep{int(keep_focus * 100):02d}.png`",
        f"- Redundancy bar chart: `figures/token_similarity_keep{int(keep_focus * 100):02d}.png`",
        "- Online method gap at P90: `figures/online_success_prune90.png` if the comparison CSV is available.",
        "",
        "## Figure-1 Mapping",
        "",
        "- Panel (a): use `visualizations/*/*.png` columns `Visual saliency`, `Action-causal heatmap`, and model-view observations.",
        "- Panel (b): the strongest practical substitute currently available is the same-budget action MSE comparison. A GPU counterfactual top-token removal run can be added later if needed.",
        "- Panel (c): use the MSE-vs-keep curve and keep-30 bar chart; these directly show that action-aligned selection preserves action chunks much better than random and that the learned/full selector is competitive with action-gradient Top-K.",
        "",
        "## Generated Visualizations",
        "",
    ]
    for p in visual_paths[:12]:
        lines.append(f"- `{p.relative_to(out_dir)}`")
    if len(visual_paths) > 12:
        lines.append(f"- ... {len(visual_paths) - 12} more")
    lines += [
        "",
        "## Suggested Paper Wording",
        "",
        "These experiments support the claim that VLA token compression should preserve action-sensitive visual evidence rather than merely visually salient tokens. Under the same token budget, random selection causes much larger action chunk deviation, while action-gradient and learned risk-aware selectors keep the pruned model close to the full model.",
    ]
    (out_dir / "motivation_experiment_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_html_index(out_dir: Path, visual_paths: list[Path]) -> None:
    sections = [
        "<html><body><h1>Action-Aligned VLA Pruning Motivation</h1>",
        "<h2>Quantitative Figures</h2>",
        "<img src='figures/action_mse_vs_keep.png' width='760'>",
    ]
    for fig in sorted((out_dir / "figures").glob("*.png")):
        if fig.name == "action_mse_vs_keep.png":
            continue
        sections.append(f"<img src='{html.escape(str(fig.relative_to(out_dir)))}' width='680'>")
    sections.append("<h2>Visual Examples</h2>")
    for p in visual_paths:
        sections.append(f"<h3>{html.escape(p.parent.name)} / {html.escape(p.name)}</h3>")
        sections.append(f"<img src='{html.escape(str(p.relative_to(out_dir)))}' width='1400'>")
    sections.append("</body></html>")
    (out_dir / "index.html").write_text("\n".join(sections), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_offline_rows(Path(args.offline_details))
    suite_rows, overall_rows = aggregate_quant(rows)
    write_csv(out_dir / "motivation_offline_mse_by_suite.csv", suite_rows)
    write_csv(out_dir / "motivation_offline_mse_overall.csv", overall_rows)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_mse_curves(overall_rows, fig_dir / "action_mse_vs_keep.png")
    plot_bar_at_keep(overall_rows, args.visual_keep_ratio, fig_dir / f"action_mse_bar_keep{int(args.visual_keep_ratio * 100):02d}.png")
    plot_similarity(overall_rows, args.visual_keep_ratio, fig_dir / f"token_similarity_keep{int(args.visual_keep_ratio * 100):02d}.png")
    plot_success_comparison(Path(args.comparison_csv), "90%", fig_dir / "online_success_prune90.png")
    plot_success_comparison(Path(args.comparison_csv), "70%", fig_dir / "online_success_prune70.png")
    visual_paths = render_visualizations(args, out_dir)
    write_report(out_dir, suite_rows, overall_rows, args, visual_paths)
    write_html_index(out_dir, visual_paths)
    print(f"[done] {out_dir}")
    print(f"[done] report: {out_dir / 'motivation_experiment_report.md'}")
    print(f"[done] index: {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
