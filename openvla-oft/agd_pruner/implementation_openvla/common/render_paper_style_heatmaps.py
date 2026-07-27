#!/usr/bin/env python3
"""Render paper-style heatmap panels from saved action-gradient label records."""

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

from causal_pruning.common.masks import grid_shape, make_cam_ids, topk_mask


SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
DEFAULT_EPISODES = {
    "libero_spatial": 0,
    "libero_object": 0,
    "libero_goal": 3,
    "libero_10": 7,
}
PRUNE_RATES = [0.30, 0.50, 0.70, 0.90]
CAMERA_NAMES = ["agentview", "wrist"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label_dir", default="outputs/causal_pruning_v3_mixed_self_residual_labels")
    parser.add_argument("--output_root", default="visual/pruning_masks_heatmaps_4tasks_20260616")
    parser.add_argument("--score_key", default="causal_scores_log1p_sum_norm")
    parser.add_argument("--attention_key", default="action_attention_scores")
    parser.add_argument("--frames_per_sample", type=int, default=20)
    parser.add_argument("--panel_width", type=int, default=150)
    parser.add_argument("--heat_alpha", type=float, default=0.64)
    parser.add_argument("--region_alpha", type=float, default=0.46)
    parser.add_argument("--mask_alpha", type=float, default=0.74)
    parser.add_argument("--cmap", default="turbo")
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


FONT_TITLE = load_font(15, bold=True)
FONT = load_font(13)
FONT_SMALL = load_font(11)
FONT_ROW = load_font(13, bold=True)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, width: int) -> list[str]:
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
    return lines[:2]


def decode_image(rec: dict, cam: int) -> Image.Image:
    raw = rec.get("images", [None, None])[cam]
    if raw is None:
        raise ValueError("Record has no embedded image bytes.")
    return Image.open(BytesIO(raw)).convert("RGB")


def normalize01(x: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(arr.min(initial=0.0))
    hi = float(arr.max(initial=0.0))
    if hi - lo <= 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def resize_panel(img: Image.Image, width: int) -> Image.Image:
    height = max(1, round(img.height * width / img.width))
    return img.resize((width, height), Image.Resampling.BICUBIC)


def per_camera_keep(scores: np.ndarray, prune_rate: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    return topk_mask(scores, 1.0 - float(prune_rate), cam_ids=make_cam_ids(scores.size, num_cams=2), per_camera=True).astype(bool)


def score_grid(scores: np.ndarray) -> np.ndarray:
    vals = normalize01(scores)
    gh, gw = grid_shape(vals.size)
    grid = np.zeros(gh * gw, dtype=np.float32)
    grid[: vals.size] = vals
    return grid.reshape(gh, gw)


def heat_overlay(img: Image.Image, scores: np.ndarray, cmap_name: str, alpha: float) -> Image.Image:
    grid = score_grid(scores)
    small = Image.fromarray(np.uint8(np.clip(grid, 0, 1) * 255))
    heat = small.resize(img.size, Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(radius=4.0))
    heat_arr = np.asarray(heat, dtype=np.float32) / 255.0
    colors = (cm.get_cmap(cmap_name)(heat_arr)[..., :3] * 255).astype(np.uint8)
    return Image.blend(img.convert("RGB"), Image.fromarray(colors, mode="RGB"), float(alpha))


def token_boxes(width: int, height: int, n: int):
    gh, gw = grid_shape(n)
    for idx in range(n):
        y, x = divmod(idx, gw)
        x0 = round(x * width / gw)
        x1 = round((x + 1) * width / gw)
        y0 = round(y * height / gh)
        y1 = round((y + 1) * height / gh)
        yield idx, int(x0), int(y0), int(x1), int(y1)


def important_region(img: Image.Image, keep: np.ndarray, alpha: float) -> Image.Image:
    base = img.convert("RGBA")
    gray = Image.new("RGBA", base.size, (75, 75, 75, 84))
    base = Image.alpha_composite(base, gray)
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    orange = (205, 100, 55, int(255 * alpha))
    edge = (220, 130, 75, int(255 * min(0.95, alpha + 0.20)))
    for idx, x0, y0, x1, y1 in token_boxes(base.width, base.height, keep.size):
        if bool(keep[idx]):
            draw.rectangle((x0, y0, max(x0, x1), max(y0, y1)), fill=orange)
            draw.rectangle((x0, y0, max(x0, x1), max(y0, y1)), outline=edge, width=1)
    return Image.alpha_composite(base, overlay).convert("RGB")


def pruning_mask(img: Image.Image, keep: np.ndarray, alpha: float) -> Image.Image:
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    dark = (38, 38, 38, int(255 * alpha))
    for idx, x0, y0, x1, y1 in token_boxes(base.width, base.height, keep.size):
        if not bool(keep[idx]):
            draw.rectangle((x0, y0, max(x0, x1), max(y0, y1)), fill=dark)
    return Image.alpha_composite(base, overlay).convert("RGB")


def add_metadata(sheet: Image.Image, rec: dict, sample_name: str) -> Image.Image:
    tmp = Image.new("RGB", (sheet.width, 10), (255, 255, 255))
    dtmp = ImageDraw.Draw(tmp)
    instr = str(rec.get("instruction", ""))
    lines = [
        f"{sample_name} | {rec['suite']} | episode {int(rec['episode_index'])} | step {int(rec['step_index'])}",
        *wrap_text(dtmp, f"Instruction: {instr}", FONT, sheet.width - 24),
    ]
    h = 14 + 19 * len(lines)
    out = Image.new("RGB", (sheet.width, sheet.height + h), (255, 255, 255))
    out.paste(sheet, (0, h))
    draw = ImageDraw.Draw(out)
    y = 8
    for i, line in enumerate(lines):
        draw.text((12, y), line, font=FONT_TITLE if i == 0 else FONT, fill=(0, 0, 0))
        y += 19
    return out


def render_frame(rec: dict, out_path: Path, args: argparse.Namespace, sample_name: str) -> None:
    scores = np.asarray(rec[args.score_key], dtype=np.float32).reshape(-1)
    attn = np.asarray(rec.get(args.attention_key, rec[args.score_key]), dtype=np.float32).reshape(-1)
    per = scores.size // 2

    columns: list[tuple[str, int, float, Image.Image, np.ndarray, np.ndarray, np.ndarray]] = []
    for cam in range(2):
        original = resize_panel(decode_image(rec, cam), args.panel_width)
        cam_scores = scores[cam * per : (cam + 1) * per]
        cam_attn = attn[cam * per : (cam + 1) * per]
        for rate in PRUNE_RATES:
            keep = per_camera_keep(scores, rate)[cam * per : (cam + 1) * per]
            columns.append((CAMERA_NAMES[cam], cam, rate, original, cam_scores, cam_attn, keep))

    row_labels = ["Relevance\nHeatmap", "Important\nRegion", "Visual\nAttention\nPatterns", "Pruning\nMask"]
    cell_w = args.panel_width
    cell_h = columns[0][3].height
    row_label_w = 86
    gap = 5
    top_h = 42
    width = row_label_w + len(columns) * cell_w + (len(columns) + 1) * gap
    height = top_h + 4 * cell_h + 5 * gap
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for j, (cam_name, _cam, rate, _img, _scores, _attn, _keep) in enumerate(columns):
        x = row_label_w + gap + j * (cell_w + gap)
        title = f"{cam_name}\nP{int(rate * 100)}"
        for line_i, line in enumerate(title.splitlines()):
            tw = draw.textbbox((0, 0), line, font=FONT_SMALL if line_i else FONT)[2]
            draw.text((x + (cell_w - tw) // 2, 5 + 17 * line_i), line, font=FONT_SMALL if line_i else FONT, fill=(0, 0, 0))

    for i, label in enumerate(row_labels):
        y = top_h + gap + i * (cell_h + gap)
        for line_i, line in enumerate(label.splitlines()):
            bbox = draw.textbbox((0, 0), line, font=FONT_ROW)
            draw.text((row_label_w - 8 - (bbox[2] - bbox[0]), y + cell_h // 2 - 22 + 16 * line_i), line, font=FONT_ROW, fill=(0, 0, 0))
        for j, (_cam_name, _cam, _rate, img, cam_scores, cam_attn, keep) in enumerate(columns):
            x = row_label_w + gap + j * (cell_w + gap)
            if i == 0:
                panel = heat_overlay(img, cam_scores, args.cmap, args.heat_alpha)
            elif i == 1:
                panel = important_region(img, keep, args.region_alpha)
            elif i == 2:
                panel = heat_overlay(img, cam_attn, args.cmap, args.heat_alpha)
            else:
                panel = pruning_mask(img, keep, args.mask_alpha)
            canvas.paste(panel, (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    add_metadata(canvas, rec, sample_name).save(out_path)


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
    out: list[tuple[str, int, list[dict]]] = []
    if args.samples:
        items = []
        for item in args.samples:
            suite, ep_s = item.split(":", 1)
            items.append((suite, int(ep_s)))
    else:
        items = [(suite, DEFAULT_EPISODES[suite]) for suite in SUITES]

    for suite, ep in items:
        grouped = load_grouped(label_dir, suite)
        if ep not in grouped or len(grouped[ep]) < args.frames_per_sample:
            ep = next(e for e in sorted(grouped) if len(grouped[e]) >= args.frames_per_sample)
        out.append((suite, ep, grouped[ep][: args.frames_per_sample]))
    return out


def main() -> None:
    args = parse_args()
    root = Path(args.output_root)
    sections = ["<html><body><h1>Paper-Style Heatmap Panels</h1>"]
    for idx, (suite, ep, records) in enumerate(select_samples(args), start=1):
        instr = str(records[0].get("instruction", ""))
        sample_name = f"sample{idx:02d}_{suite}_ep{ep:04d}_{safe_name(instr, 48)}"
        sample_dir = root / sample_name
        paper_dir = sample_dir / "paper_style_heatmaps"
        for frame_idx, rec in enumerate(records):
            out_path = paper_dir / f"frame_{frame_idx:02d}_step{int(rec['step_index']):04d}.png"
            render_frame(rec, out_path, args, sample_name)
        first = next(paper_dir.glob("frame_*.png"))
        sections.append(
            f"<section><h2>{html.escape(sample_name)}</h2><p>{html.escape(instr)}</p>"
            f"<a href='{html.escape(str(first.relative_to(root)))}'>first paper-style frame</a><br>"
            f"<img src='{html.escape(str(first.relative_to(root)))}' width='1200'></section>"
        )
        print(f"[done] {paper_dir}")
    sections.append("</body></html>")
    (root / "paper_style_heatmaps_index.html").write_text("\n".join(sections), encoding="utf-8")
    print(f"[done] {root / 'paper_style_heatmaps_index.html'}")


if __name__ == "__main__":
    main()
