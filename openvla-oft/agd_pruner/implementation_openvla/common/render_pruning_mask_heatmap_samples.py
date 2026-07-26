#!/usr/bin/env python3
"""Render per-frame pruning masks and causal heatmaps from saved label records."""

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
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.masks import grid_shape, make_cam_ids, topk_mask


SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
PRUNE_RATES = [0.30, 0.50, 0.70, 0.90]
CAMERA_NAMES = ["agentview", "wrist"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label_dir", default="outputs/causal_pruning_v3_mixed_self_residual_labels")
    parser.add_argument("--output_dir", default="visual/pruning_masks_heatmaps_4tasks_20260616")
    parser.add_argument("--score_key", default="causal_scores_log1p_sum_norm")
    parser.add_argument("--samples", nargs="*", default=None, help="Optional entries like libero_goal:3.")
    parser.add_argument("--frames_per_sample", type=int, default=20)
    parser.add_argument("--alpha_mask", type=float, default=0.72)
    parser.add_argument("--alpha_heatmap", type=float, default=0.58)
    parser.add_argument("--panel_width", type=int, default=224)
    parser.add_argument("--cmap", default="turbo")
    return parser.parse_args()


def safe_name(text: str, limit: int = 72) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    return text[:limit].strip("_") or "sample"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT = load_font(16)
FONT_SMALL = load_font(13)
FONT_BOLD = load_font(17, bold=True)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, width: int) -> list[str]:
    words = str(text).split()
    lines: list[str] = []
    cur = ""
    for word in words:
        trial = f"{cur} {word}".strip()
        if draw.textbbox((0, 0), trial, font=font)[2] <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines[:3]


def decode_image(rec: dict, cam: int) -> Image.Image:
    raw = rec.get("images", [None, None])[cam]
    if raw is None:
        raise ValueError("Label record has no embedded images; use full label pkl with image_storage=jpg.")
    return Image.open(BytesIO(raw)).convert("RGB")


def normalize01(scores: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(arr.min(initial=0.0))
    hi = float(arr.max(initial=0.0))
    if hi - lo <= 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def per_camera_keep(scores: np.ndarray, keep_ratio: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    return topk_mask(scores, keep_ratio, cam_ids=make_cam_ids(scores.size, num_cams=2), per_camera=True).astype(bool)


def resize_panel(img: Image.Image, width: int) -> Image.Image:
    h = max(1, round(img.height * width / img.width))
    return img.resize((width, h), Image.Resampling.BICUBIC)


def token_boxes(width: int, height: int, n: int):
    gh, gw = grid_shape(n)
    for idx in range(n):
        y, x = divmod(idx, gw)
        x0 = round(x * width / gw)
        x1 = round((x + 1) * width / gw)
        y0 = round(y * height / gh)
        y1 = round((y + 1) * height / gh)
        yield idx, int(x0), int(y0), int(x1), int(y1)


def overlay_mask(img: Image.Image, keep: np.ndarray, alpha: float) -> Image.Image:
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    gray = (38, 38, 38, int(255 * alpha))
    for idx, x0, y0, x1, y1 in token_boxes(base.width, base.height, keep.size):
        if not bool(keep[idx]):
            draw.rectangle((x0, y0, max(x0, x1), max(y0, y1)), fill=gray)
    return Image.alpha_composite(base, overlay).convert("RGB")


def overlay_heatmap(img: Image.Image, scores: np.ndarray, cmap_name: str, alpha: float) -> Image.Image:
    vals = normalize01(scores)
    gh, gw = grid_shape(vals.size)
    grid = np.zeros(gh * gw, dtype=np.float32)
    grid[: vals.size] = vals
    grid = grid.reshape(gh, gw)
    heat_small = Image.fromarray(np.uint8(np.clip(grid, 0, 1) * 255), mode="L")
    heat = np.asarray(heat_small.resize(img.size, Image.Resampling.NEAREST), dtype=np.float32) / 255.0
    colors = (cm.get_cmap(cmap_name)(heat)[..., :3] * 255).astype(np.uint8)
    color_img = Image.fromarray(colors, mode="RGB")
    return Image.blend(img.convert("RGB"), color_img, alpha=float(alpha))


def add_title(panel: Image.Image, title: str) -> Image.Image:
    bar_h = 26
    out = Image.new("RGB", (panel.width, panel.height + bar_h), (248, 248, 248))
    out.paste(panel, (0, bar_h))
    draw = ImageDraw.Draw(out)
    tw = draw.textbbox((0, 0), title, font=FONT_SMALL)[2]
    draw.text(((panel.width - tw) // 2, 6), title, fill=(20, 20, 20), font=FONT_SMALL)
    return out


def assemble_grid(header: list[str], row_labels: list[str], rows: list[list[Image.Image]]) -> Image.Image:
    cell_w = max(cell.width for row in rows for cell in row)
    cell_h = max(cell.height for row in rows for cell in row)
    label_w = 94
    gap = 8
    top_h = 34
    width = label_w + len(header) * cell_w + (len(header) + 1) * gap
    height = top_h + len(rows) * cell_h + (len(rows) + 1) * gap
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for j, title in enumerate(header):
        x = label_w + gap + j * (cell_w + gap)
        tw = draw.textbbox((0, 0), title, font=FONT_BOLD)[2]
        draw.text((x + (cell_w - tw) // 2, 8), title, fill=(20, 20, 20), font=FONT_BOLD)
    for i, row in enumerate(rows):
        y = top_h + gap + i * (cell_h + gap)
        draw.text((10, y + cell_h // 2 - 8), row_labels[i], fill=(20, 20, 20), font=FONT_BOLD)
        for j, cell in enumerate(row):
            x = label_w + gap + j * (cell_w + gap)
            if cell.size != (cell_w, cell_h):
                padded = Image.new("RGB", (cell_w, cell_h), (245, 245, 245))
                padded.paste(cell, ((cell_w - cell.width) // 2, (cell_h - cell.height) // 2))
                cell = padded
            canvas.paste(cell, (x, y))
    return canvas


def add_metadata_header(image: Image.Image, rec: dict, sample_name: str) -> Image.Image:
    tmp = Image.new("RGB", (image.width, 10), (255, 255, 255))
    draw_tmp = ImageDraw.Draw(tmp)
    instruction = str(rec.get("instruction", rec.get("language_instruction", "")))
    lines = [
        f"{sample_name} | {rec['suite']} | episode {int(rec['episode_index'])} | step {int(rec['step_index'])}",
        *wrap_text(draw_tmp, f"Instruction: {instruction}", FONT, image.width - 28),
    ]
    header_h = 20 + 22 * len(lines)
    out = Image.new("RGB", (image.width, image.height + header_h), (255, 255, 255))
    out.paste(image, (0, header_h))
    draw = ImageDraw.Draw(out)
    y = 12
    for i, line in enumerate(lines):
        draw.text((14, y), line, fill=(15, 15, 15), font=FONT_BOLD if i == 0 else FONT)
        y += 22
    return out


def render_mask_frame(rec: dict, out_path: Path, panel_width: int, alpha: float, score_key: str, sample_name: str) -> None:
    scores = np.asarray(rec[score_key], dtype=np.float32).reshape(-1)
    per = scores.size // 2
    keeps = {rate: per_camera_keep(scores, 1.0 - rate) for rate in PRUNE_RATES}
    rows: list[list[Image.Image]] = []
    for cam in range(2):
        original = resize_panel(decode_image(rec, cam), panel_width)
        row = [original]
        for rate in PRUNE_RATES:
            cam_keep = keeps[rate][cam * per : (cam + 1) * per]
            row.append(overlay_mask(original, cam_keep, alpha))
        rows.append(row)
    header = ["Original", "Prune 30%", "Prune 50%", "Prune 70%", "Prune 90%"]
    grid = assemble_grid(header, CAMERA_NAMES, rows)
    add_metadata_header(grid, rec, sample_name).save(out_path)


def render_heatmap_frame(rec: dict, out_path: Path, panel_width: int, alpha: float, score_key: str, sample_name: str, cmap_name: str) -> None:
    scores = np.asarray(rec[score_key], dtype=np.float32).reshape(-1)
    per = scores.size // 2
    keeps = {rate: per_camera_keep(scores, 1.0 - rate) for rate in PRUNE_RATES}
    rows: list[list[Image.Image]] = []
    for cam in range(2):
        original = resize_panel(decode_image(rec, cam), panel_width)
        cam_scores = scores[cam * per : (cam + 1) * per]
        heat = overlay_heatmap(original, cam_scores, cmap_name, alpha)
        row = [original, heat]
        for rate in PRUNE_RATES:
            cam_keep = keeps[rate][cam * per : (cam + 1) * per]
            row.append(overlay_mask(heat, cam_keep, 0.48))
        rows.append(row)
    header = ["Original", "Causal Heatmap", "Top 70%", "Top 50%", "Top 30%", "Top 10%"]
    grid = assemble_grid(header, CAMERA_NAMES, rows)
    add_metadata_header(grid, rec, sample_name).save(out_path)


def load_suite_records(label_dir: Path, suite: str) -> dict[int, list[dict]]:
    records = pickle.load(open(label_dir / f"gradient_labels_{suite}.pkl", "rb"))
    grouped: dict[int, list[dict]] = defaultdict(list)
    for rec in records:
        if rec.get("images") is not None:
            rec["suite"] = suite
            grouped[int(rec["episode_index"])].append(rec)
    for ep in list(grouped):
        grouped[ep] = sorted(grouped[ep], key=lambda r: (int(r["step_index"]), int(r.get("sample_rank_in_episode", 0))))
    return grouped


def choose_samples(label_dir: Path, samples: list[str] | None, frames_per_sample: int) -> list[tuple[str, int, list[dict]]]:
    chosen: list[tuple[str, int, list[dict]]] = []
    if samples:
        for item in samples:
            suite, ep_s = item.split(":", 1)
            grouped = load_suite_records(label_dir, suite)
            ep = int(ep_s)
            chosen.append((suite, ep, grouped[ep][:frames_per_sample]))
        return chosen

    defaults = {
        "libero_spatial": 0,
        "libero_object": 0,
        "libero_goal": 3,
        "libero_10": 7,
    }
    for suite in SUITES:
        grouped = load_suite_records(label_dir, suite)
        ep = defaults.get(suite, sorted(grouped)[0])
        if len(grouped.get(ep, [])) < frames_per_sample:
            ep = next(e for e in sorted(grouped) if len(grouped[e]) >= frames_per_sample)
        chosen.append((suite, ep, grouped[ep][:frames_per_sample]))
    return chosen


def main() -> None:
    args = parse_args()
    label_dir = Path(args.label_dir)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    samples = choose_samples(label_dir, args.samples, args.frames_per_sample)

    index_sections = ["<html><body><h1>Pruning Masks and Causal Heatmaps</h1>"]
    for sample_idx, (suite, ep, records) in enumerate(samples, start=1):
        if not records:
            print(f"[WARN] no records for {suite}:{ep}")
            continue
        instr = str(records[0].get("instruction", ""))
        sample_name = f"sample{sample_idx:02d}_{suite}_ep{ep:04d}_{safe_name(instr, 48)}"
        sample_dir = out_root / sample_name
        mask_dir = sample_dir / "masks"
        heat_dir = sample_dir / "heatmaps"
        mask_dir.mkdir(parents=True, exist_ok=True)
        heat_dir.mkdir(parents=True, exist_ok=True)
        for frame_idx, rec in enumerate(records[: args.frames_per_sample]):
            render_mask_frame(
                rec,
                mask_dir / f"frame_{frame_idx:02d}_step{int(rec['step_index']):04d}.png",
                args.panel_width,
                args.alpha_mask,
                args.score_key,
                sample_name,
            )
            render_heatmap_frame(
                rec,
                heat_dir / f"frame_{frame_idx:02d}_step{int(rec['step_index']):04d}.png",
                args.panel_width,
                args.alpha_heatmap,
                args.score_key,
                sample_name,
                args.cmap,
            )
        (sample_dir / "metadata.txt").write_text(
            f"sample={sample_name}\nsuite={suite}\nepisode={ep}\nframes={len(records[:args.frames_per_sample])}\n"
            f"score_key={args.score_key}\ninstruction={instr}\n",
            encoding="utf-8",
        )
        first_mask = next(mask_dir.glob("frame_*.png"))
        first_heat = next(heat_dir.glob("frame_*.png"))
        index_sections.append(
            f"<section><h2>{html.escape(sample_name)}</h2><p>{html.escape(instr)}</p>"
            f"<p><a href='{html.escape(str(first_mask.relative_to(out_root)))}'>first mask frame</a> | "
            f"<a href='{html.escape(str(first_heat.relative_to(out_root)))}'>first heatmap frame</a></p>"
            f"<img src='{html.escape(str(first_mask.relative_to(out_root)))}' width='1200'>"
            f"<img src='{html.escape(str(first_heat.relative_to(out_root)))}' width='1200'></section>"
        )
        print(f"[done] {sample_dir}")
    index_sections.append("</body></html>")
    (out_root / "index.html").write_text("\n".join(index_sections), encoding="utf-8")
    print(f"[done] index: {out_root / 'index.html'}")


if __name__ == "__main__":
    main()
