#!/usr/bin/env python3
"""Render narrative motivation visualizations for VLA token pruning."""

from __future__ import annotations

import argparse
import html
import pickle
import re
import sys
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.masks import grid_shape, local_mean_scores, make_cam_ids, topk_mask


SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
DEFAULT_EPISODES = {
    "libero_spatial": 0,
    "libero_object": 0,
    "libero_goal": 3,
    "libero_10": 7,
}
PRUNE_RATES = [0.30, 0.50, 0.70, 0.90]
CAMERA_NAMES = ["agentview", "wrist"]
METHOD_DIRS = [
    "motivation_task_conditioned",
    "motivation_method_comparison",
    "motivation_ours_disagreement",
    "motivation_risk_map",
    "motivation_main_story",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label_dir", default="outputs/causal_pruning_v3_mixed_self_residual_labels")
    parser.add_argument("--output_root", default="visual/pruning_masks_heatmaps_4tasks_20260616")
    parser.add_argument("--frames_per_sample", type=int, default=20)
    parser.add_argument("--panel_width", type=int, default=168)
    parser.add_argument("--score_key", default="causal_scores_log1p_sum_norm")
    parser.add_argument("--attention_key", default="action_attention_scores")
    parser.add_argument("--semantic_key", default="vl_semantic_attention_scores")
    parser.add_argument("--text_key", default="text_attention_scores")
    parser.add_argument("--mask_alpha", type=float, default=0.74)
    parser.add_argument("--heat_alpha", type=float, default=0.62)
    parser.add_argument("--samples", nargs="*", default=None, help="Optional entries like libero_goal:3.")
    return parser.parse_args()


def safe_name(text: str, limit: int = 72) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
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


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, width: int, max_lines: int = 2) -> list[str]:
    words = str(text).split()
    lines: list[str] = []
    cur = ""
    for word in words:
        trial = f"{cur} {word}".strip()
        if not cur or draw.textbbox((0, 0), trial, font=font)[2] <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines[:max_lines]


def decode_image(rec: dict, cam: int) -> Image.Image:
    raw = rec.get("images", [None, None])[cam]
    if raw is None:
        raise ValueError("Record has no embedded image bytes.")
    return preprocess_model_view(Image.open(BytesIO(raw)).convert("RGB"))


def preprocess_model_view(img: Image.Image) -> Image.Image:
    """Match the 224px OpenVLA image path used before vision-token scoring."""
    if img.size != (224, 224):
        img = img.resize((224, 224), Image.Resampling.LANCZOS)
    # OpenVLA-OFT center_crop_image uses area scale 0.9, then resizes to 224.
    side = int(round(224 * np.sqrt(0.9)))
    left = (224 - side) // 2
    top = (224 - side) // 2
    img = img.crop((left, top, left + side, top + side))
    return img.resize((224, 224), Image.Resampling.BICUBIC)


def resize_panel(img: Image.Image, width: int) -> Image.Image:
    height = max(1, round(img.height * width / img.width))
    return img.resize((width, height), Image.Resampling.BICUBIC)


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
        if idx.size == 0:
            continue
        out[idx] = normalize01(arr[idx])
    return out


def get_scores(rec: dict, key: str, fallback: str) -> np.ndarray:
    val = rec.get(key)
    if val is None:
        val = rec[fallback]
    return np.asarray(val, dtype=np.float32).reshape(-1)


def nondegenerate_scores(rec: dict, key: str, fallback: str) -> np.ndarray:
    scores = get_scores(rec, key, fallback)
    finite = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    if finite.size == 0 or float(finite.max(initial=0.0) - finite.min(initial=0.0)) <= 1e-8:
        return get_scores(rec, fallback, fallback)
    return scores


def fused_risk(rec: dict, args: argparse.Namespace) -> np.ndarray:
    mixed = normalize01_per_camera(get_scores(rec, args.score_key, args.score_key))
    self_scores = normalize01_per_camera(nondegenerate_scores(rec, "causal_scores_self_raw", args.score_key))
    residual = normalize01_per_camera(nondegenerate_scores(rec, "causal_scores_residual_raw", args.score_key))
    return normalize01_per_camera(0.55 * mixed + 0.25 * residual + 0.20 * self_scores)


def split_cam(scores: np.ndarray, cam: int) -> np.ndarray:
    per = scores.size // 2
    return np.asarray(scores[cam * per : (cam + 1) * per], dtype=np.float32)


def token_boxes(width: int, height: int, n: int):
    gh, gw = grid_shape(n)
    for idx in range(n):
        y, x = divmod(idx, gw)
        x0 = round(x * width / gw)
        x1 = round((x + 1) * width / gw)
        y0 = round(y * height / gh)
        y1 = round((y + 1) * height / gh)
        yield idx, int(x0), int(y0), int(x1), int(y1)


def keep_from_scores(scores: np.ndarray, prune_rate: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    return topk_mask(scores, 1.0 - float(prune_rate), cam_ids=make_cam_ids(scores.size, num_cams=2), per_camera=True).astype(bool)


def method_score_bank(rec: dict, args: argparse.Namespace) -> dict[str, np.ndarray]:
    """Compare available label objectives without pretending they are exact baselines."""
    mixed = normalize01_per_camera(get_scores(rec, args.score_key, args.score_key))
    self_scores = normalize01_per_camera(nondegenerate_scores(rec, "causal_scores_self_raw", args.score_key))
    residual = normalize01_per_camera(nondegenerate_scores(rec, "causal_scores_residual_raw", args.score_key))
    cam_ids = make_cam_ids(mixed.size, num_cams=2)
    spatial = normalize01_per_camera(local_mean_scores(mixed, cam_ids, alpha=0.75, local_window=3, per_camera=True))
    return {
        "Global mixed": normalize01(mixed),
        "Self-action": self_scores,
        "Residual": residual,
        "Spatial smooth": spatial,
        "Mixed label": mixed,
        "Ours": fused_risk(rec, args),
    }


def method_keeps(rec: dict, args: argparse.Namespace, prune_rate: float = 0.70) -> dict[str, np.ndarray]:
    return {name: keep_from_scores(scores, prune_rate) for name, scores in method_score_bank(rec, args).items()}


def keep_spatial_center(n_total: int, prune_rate: float) -> np.ndarray:
    per = n_total // 2
    keep = np.zeros(n_total, dtype=bool)
    k = max(1, int(round(per * (1.0 - prune_rate))))
    for cam in range(2):
        scores = []
        gh, gw = grid_shape(per)
        for idx in range(per):
            y, x = divmod(idx, gw)
            cy = (y + 0.5) / gh - 0.5
            cx = (x + 0.5) / gw - 0.5
            scores.append(-(cx * cx + cy * cy))
        order = np.argsort(np.asarray(scores))[::-1][:k]
        keep[cam * per + order] = True
    return keep


def heat_overlay(img: Image.Image, scores: np.ndarray, alpha: float, cmap_name: str = "turbo") -> Image.Image:
    vals = normalize01(scores)
    gh, gw = grid_shape(vals.size)
    grid = np.zeros(gh * gw, dtype=np.float32)
    grid[: vals.size] = vals
    small = Image.fromarray(np.uint8(grid.reshape(gh, gw) * 255), mode="L")
    heat = small.resize(img.size, Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(radius=3.5))
    arr = np.asarray(heat, dtype=np.float32) / 255.0
    colors = (cm.get_cmap(cmap_name)(arr)[..., :3] * 255).astype(np.uint8)
    return Image.blend(img.convert("RGB"), Image.fromarray(colors, mode="RGB"), float(alpha))


def risk_overlay(img: Image.Image, scores: np.ndarray, alpha: float) -> Image.Image:
    return heat_overlay(img, scores, alpha, cmap_name="turbo")


def mask_overlay(img: Image.Image, keep: np.ndarray, alpha: float, color: tuple[int, int, int] = (38, 38, 38)) -> Image.Image:
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    fill = (*color, int(255 * alpha))
    for idx, x0, y0, x1, y1 in token_boxes(base.width, base.height, keep.size):
        if not bool(keep[idx]):
            draw.rectangle((x0, y0, max(x0, x1), max(y0, y1)), fill=fill)
    return Image.alpha_composite(base, overlay).convert("RGB")


def evidence_overlay(
    img: Image.Image,
    red_mask: np.ndarray,
    green_mask: np.ndarray | None = None,
    red_fill: tuple[int, int, int, int] = (220, 40, 40, 105),
) -> Image.Image:
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    if green_mask is not None:
        for idx, x0, y0, x1, y1 in token_boxes(base.width, base.height, green_mask.size):
            if bool(green_mask[idx]):
                draw.rectangle((x0, y0, max(x0, x1), max(y0, y1)), outline=(40, 200, 90, 230), width=2)
    for idx, x0, y0, x1, y1 in token_boxes(base.width, base.height, red_mask.size):
        if bool(red_mask[idx]):
            draw.rectangle((x0, y0, max(x0, x1), max(y0, y1)), fill=red_fill, outline=(230, 0, 0, 240), width=2)
    return Image.alpha_composite(base, overlay).convert("RGB")


def add_panel_title(img: Image.Image, title: str, subtitle: str | None = None) -> Image.Image:
    bar_h = 34 if subtitle else 23
    out = Image.new("RGB", (img.width, img.height + bar_h), (255, 255, 255))
    out.paste(img, (0, bar_h))
    draw = ImageDraw.Draw(out)
    tw = draw.textbbox((0, 0), title, font=FONT_BOLD)[2]
    draw.text(((img.width - tw) // 2, 4), title, fill=(15, 15, 15), font=FONT_BOLD)
    if subtitle:
        sw = draw.textbbox((0, 0), subtitle, font=FONT_XS)[2]
        draw.text(((img.width - sw) // 2, 20), subtitle, fill=(70, 70, 70), font=FONT_XS)
    return out


def sheet_grid(
    headers: list[str],
    row_labels: list[str],
    cells: list[list[Image.Image]],
    instr: str,
    sample_name: str,
    rec: dict,
    note: str,
) -> Image.Image:
    cell_w = max(cell.width for row in cells for cell in row)
    cell_h = max(cell.height for row in cells for cell in row)
    label_w = 112
    gap = 7
    top_h = 42
    title_h = 78
    width = label_w + len(headers) * cell_w + (len(headers) + 1) * gap
    height = title_h + top_h + len(cells) * cell_h + (len(cells) + 1) * gap
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    short_sample = "_".join(sample_name.split("_")[:3])
    draw.text((12, 8), f"{short_sample} | {rec['suite']} | ep {int(rec['episode_index'])} | step {int(rec['step_index'])}", font=FONT_TITLE, fill=(0, 0, 0))
    y = 30
    for line in wrap_text(draw, f"Instruction: {instr}", FONT, width - 24, max_lines=2):
        draw.text((12, y), line, font=FONT, fill=(20, 20, 20))
        y += 18
    draw.text((12, y), note, font=FONT_SMALL, fill=(70, 70, 70))
    for j, title in enumerate(headers):
        x = label_w + gap + j * (cell_w + gap)
        for i, line in enumerate(title.split("\n")):
            tw = draw.textbbox((0, 0), line, font=FONT_SMALL if i else FONT_BOLD)[2]
            draw.text((x + (cell_w - tw) // 2, title_h + 4 + i * 16), line, font=FONT_SMALL if i else FONT_BOLD, fill=(15, 15, 15))
    for i, row in enumerate(cells):
        y0 = title_h + top_h + gap + i * (cell_h + gap)
        for li, line in enumerate(row_labels[i].split("\n")):
            bbox = draw.textbbox((0, 0), line, font=FONT_BOLD)
            draw.text((label_w - 9 - (bbox[2] - bbox[0]), y0 + cell_h // 2 - 14 + li * 16), line, font=FONT_BOLD, fill=(20, 20, 20))
        for j, cell in enumerate(row):
            x = label_w + gap + j * (cell_w + gap)
            if cell.size != (cell_w, cell_h):
                pad = Image.new("RGB", (cell_w, cell_h), (245, 245, 245))
                pad.paste(cell, ((cell_w - cell.width) // 2, (cell_h - cell.height) // 2))
                cell = pad
            canvas.paste(cell, (x, y0))
    return canvas


def camera_panels(rec: dict, args: argparse.Namespace) -> list[Image.Image]:
    return [resize_panel(decode_image(rec, cam), args.panel_width) for cam in range(2)]


def render_task_conditioned(rec: dict, out_path: Path, args: argparse.Namespace, sample_name: str) -> None:
    mixed = get_scores(rec, args.score_key, args.score_key)
    self_scores = nondegenerate_scores(rec, "causal_scores_self_raw", args.score_key)
    residual = nondegenerate_scores(rec, "causal_scores_residual_raw", args.score_key)
    risk = fused_risk(rec, args)
    headers = ["Self-action causal", "Expert residual causal", "Mixed causal", "Fused risk"]
    rows: list[list[Image.Image]] = []
    for cam, img in enumerate(camera_panels(rec, args)):
        rows.append(
            [
                heat_overlay(img, split_cam(self_scores, cam), args.heat_alpha),
                heat_overlay(img, split_cam(residual, cam), args.heat_alpha),
                heat_overlay(img, split_cam(mixed, cam), args.heat_alpha),
                risk_overlay(img, split_cam(risk, cam), args.heat_alpha),
            ]
        )
    sheet = sheet_grid(headers, CAMERA_NAMES, rows, str(rec.get("instruction", "")), sample_name, rec, "Motivation: token importance comes from nonzero gradient objectives on the model-view image.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def render_method_comparison(rec: dict, out_path: Path, args: argparse.Namespace, sample_name: str) -> None:
    keeps = method_keeps(rec, args, 0.70)
    names = ["Global mixed", "Self-action", "Residual", "Spatial smooth", "Mixed label", "Ours"]
    headers = ["Observation"] + [f"{name}\nP70" for name in names]
    rows: list[list[Image.Image]] = []
    for cam, img in enumerate(camera_panels(rec, args)):
        row = [img]
        for name in names:
            row.append(mask_overlay(img, split_cam(keeps[name], cam), args.mask_alpha))
        rows.append(row)
    sheet = sheet_grid(headers, CAMERA_NAMES, rows, str(rec.get("instruction", "")), sample_name, rec, "P70 objective-ablation masks on the model-view image; dark gray tokens are pruned.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def render_ours_disagreement(rec: dict, out_path: Path, args: argparse.Namespace, sample_name: str) -> None:
    keeps = method_keeps(rec, args, 0.70)
    ours = keeps["Ours"]
    names = ["Global mixed", "Self-action", "Residual", "Spatial smooth", "Mixed label"]
    headers = [f"{name}\nvs Ours" for name in names]
    rows: list[list[Image.Image]] = []
    for cam, img in enumerate(camera_panels(rec, args)):
        row = []
        ours_cam = split_cam(ours, cam)
        for name in names:
            base_cam = split_cam(keeps[name], cam)
            ours_only = np.logical_and(ours_cam, np.logical_not(base_cam))
            shared = np.logical_and(ours_cam, base_cam)
            panel = evidence_overlay(mask_overlay(img, base_cam, args.mask_alpha), ours_only, shared, red_fill=(235, 90, 20, 115))
            row.append(panel)
        rows.append(row)
    sheet = sheet_grid(headers, CAMERA_NAMES, rows, str(rec.get("instruction", "")), sample_name, rec, "P70 disagreement with Ours: orange/red = Ours-only kept tokens; green = kept by both.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def render_risk_map(rec: dict, out_path: Path, args: argparse.Namespace, sample_name: str) -> None:
    risk = fused_risk(rec, args)
    headers = ["Risk map", "P30 mask", "P50 mask", "P70 mask", "P90 mask"]
    rows: list[list[Image.Image]] = []
    for cam, img in enumerate(camera_panels(rec, args)):
        row = [risk_overlay(img, split_cam(risk, cam), args.heat_alpha)]
        for rate in PRUNE_RATES:
            row.append(mask_overlay(img, split_cam(keep_from_scores(risk, rate), cam), args.mask_alpha))
        rows.append(row)
    sheet = sheet_grid(headers, CAMERA_NAMES, rows, str(rec.get("instruction", "")), sample_name, rec, "Risk map: red/yellow tokens are expensive to prune; dark gray tokens are removed at each pruning rate.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def action_stability_panel(img: Image.Image, rec: dict) -> Image.Image:
    panel = img.copy()
    draw = ImageDraw.Draw(panel)
    teacher = np.asarray(rec.get("teacher_action", rec.get("expert_action_norm", np.zeros((1, 7)))), dtype=np.float32)
    residual_action = np.asarray(rec.get("residual_action_norm", np.zeros_like(teacher)), dtype=np.float32)
    teacher_norm = float(np.linalg.norm(teacher[:, :6])) if teacher.size and teacher.ndim == 2 else float(np.linalg.norm(teacher))
    residual_norm = float(np.linalg.norm(residual_action[:, :6])) if residual_action.size and residual_action.ndim == 2 else float(np.linalg.norm(residual_action))
    residual_obj = float(np.asarray(rec.get("residual_objective_value", rec.get("residual_error", 0.0))).reshape(-1)[0])
    self_obj = float(np.asarray(rec.get("self_objective_value", rec.get("objective_value", 0.0))).reshape(-1)[0])
    box_h = 70
    draw.rectangle((0, panel.height - box_h, panel.width, panel.height), fill=(255, 255, 255))
    lines = [
        f"teacher act norm: {teacher_norm:.2f}",
        f"residual act norm: {residual_norm:.2f}",
        f"self objective: {self_obj:.2f}",
        f"residual objective: {residual_obj:.1f}",
    ]
    y = panel.height - box_h + 5
    for line in lines:
        draw.text((8, y), line, font=FONT_SMALL, fill=(20, 20, 20))
        y += 16
    return panel


def render_main_story(rec: dict, out_path: Path, args: argparse.Namespace, sample_name: str) -> None:
    keeps = method_keeps(rec, args, 0.70)
    baseline_keep = keeps["Mixed label"]
    ours_keep = keeps["Ours"]
    headers = ["Observation", "Mixed label\nP70", "Ours-only\nkept tokens", "Ours fused-risk\nP70", "Label diagnostics"]
    rows: list[list[Image.Image]] = []
    for cam, img in enumerate(camera_panels(rec, args)):
        b = split_cam(baseline_keep, cam)
        o = split_cam(ours_keep, cam)
        ours_only = np.logical_and(o, np.logical_not(b))
        shared = np.logical_and(o, b)
        rows.append(
            [
                img,
                mask_overlay(img, b, args.mask_alpha),
                evidence_overlay(mask_overlay(img, b, args.mask_alpha), ours_only, shared, red_fill=(235, 90, 20, 115)),
                evidence_overlay(mask_overlay(img, o, args.mask_alpha), np.zeros_like(o), o),
                action_stability_panel(img, rec),
            ]
        )
    sheet = sheet_grid(headers, CAMERA_NAMES, rows, str(rec.get("instruction", "")), sample_name, rec, "Main motivation: risk-aware fusion preserves extra task-relevant evidence under the same P70 budget.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def load_grouped(label_dir: Path, suite: str) -> dict[int, list[dict]]:
    records = pickle.load(open(label_dir / f"gradient_labels_{suite}.pkl", "rb"))
    grouped: dict[int, list[dict]] = defaultdict(list)
    for rec in records:
        if rec.get("images") is not None:
            rec["suite"] = suite
            grouped[int(rec["episode_index"])].append(rec)
    for ep in grouped:
        grouped[ep] = sorted(grouped[ep], key=lambda r: (int(r["step_index"]), int(r.get("sample_rank_in_episode", 0))))
    return grouped


def select_samples(args: argparse.Namespace) -> list[tuple[str, int, list[dict]]]:
    label_dir = Path(args.label_dir)
    if args.samples:
        items = [(item.split(":", 1)[0], int(item.split(":", 1)[1])) for item in args.samples]
    else:
        items = [(suite, DEFAULT_EPISODES[suite]) for suite in SUITES]
    chosen: list[tuple[str, int, list[dict]]] = []
    for suite, ep in items:
        grouped = load_grouped(label_dir, suite)
        if ep not in grouped or len(grouped[ep]) < args.frames_per_sample:
            ep = next(e for e in sorted(grouped) if len(grouped[e]) >= args.frames_per_sample)
        chosen.append((suite, ep, grouped[ep][: args.frames_per_sample]))
    return chosen


def render_all_for_record(rec: dict, base_dir: Path, frame_idx: int, args: argparse.Namespace, sample_name: str) -> dict[str, Path]:
    stem = f"frame_{frame_idx:02d}_step{int(rec['step_index']):04d}.png"
    paths = {
        "motivation_task_conditioned": base_dir / "motivation_task_conditioned" / stem,
        "motivation_method_comparison": base_dir / "motivation_method_comparison" / stem,
        "motivation_ours_disagreement": base_dir / "motivation_ours_disagreement" / stem,
        "motivation_risk_map": base_dir / "motivation_risk_map" / stem,
        "motivation_main_story": base_dir / "motivation_main_story" / stem,
    }
    render_task_conditioned(rec, paths["motivation_task_conditioned"], args, sample_name)
    render_method_comparison(rec, paths["motivation_method_comparison"], args, sample_name)
    render_ours_disagreement(rec, paths["motivation_ours_disagreement"], args, sample_name)
    render_risk_map(rec, paths["motivation_risk_map"], args, sample_name)
    render_main_story(rec, paths["motivation_main_story"], args, sample_name)
    return paths


def main() -> None:
    args = parse_args()
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    sections = ["<html><body><h1>Motivation Visualizations</h1>"]
    for idx, (suite, ep, records) in enumerate(select_samples(args), start=1):
        instr = str(records[0].get("instruction", ""))
        sample_name = f"sample{idx:02d}_{suite}_ep{ep:04d}_{safe_name(instr, 48)}"
        sample_dir = root / sample_name
        frame_paths: list[tuple[int, int, dict[str, Path]]] = []
        for frame_idx, rec in enumerate(records):
            paths = render_all_for_record(rec, sample_dir, frame_idx, args, sample_name)
            frame_paths.append((frame_idx, int(rec["step_index"]), paths))
        sections.append(f"<section><h2>{html.escape(sample_name)}</h2><p>{html.escape(instr)}</p>")
        if frame_paths:
            pick = sorted(set([0, len(frame_paths) // 4, len(frame_paths) // 2, (3 * len(frame_paths)) // 4, len(frame_paths) - 1]))
            for method in METHOD_DIRS:
                sections.append(f"<h3>{html.escape(method)}</h3>")
                for frame_idx in pick:
                    local_idx, step_idx, paths = frame_paths[frame_idx]
                    rel = paths[method].relative_to(root)
                    sections.append(
                        f"<p><a href='{html.escape(str(rel))}'>frame {local_idx:02d} / step {step_idx:04d}</a></p>"
                        f"<img src='{html.escape(str(rel))}' width='1200'>"
                    )
        sections.append("</section>")
        print(f"[done] {sample_dir}")
    sections.append("</body></html>")
    index_path = root / "motivation_visualizations_index.html"
    index_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"[done] index: {index_path}")


if __name__ == "__main__":
    main()
