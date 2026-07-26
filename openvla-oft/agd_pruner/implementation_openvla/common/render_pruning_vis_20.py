#!/usr/bin/env python3
"""Render 20 clean paper-style pruning-mask comparison figures.

The script reuses the existing OpenVLA-OFT pruning-mask visual language:
semi-transparent dark token blocks are drawn over pruned visual tokens.  It
uses action-attention rollout records as the configurable FastV-style baseline
score source, and reconstructs Ours from V3mix self/residual labels with the
project's view-guarded budget selector.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tfrecord import example_pb2
from tfrecord.reader import extract_feature_dict, tfrecord_iterator

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from masks import make_cam_ids, topk_mask, view_adaptive_mask  # noqa: E402
from mixed_label_utils import mixed_scores  # noqa: E402


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PRUNE_RATES = (0.30, 0.50, 0.70, 0.90)
VIEW_NAMES = ("agentview", "wrist")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output_dir", default="outputs/pruning_vis_20")
    p.add_argument("--num_samples", type=int, default=20)
    p.add_argument("--baseline_display_name", default="FastV")
    p.add_argument("--baseline_label_root", default="outputs/libero_oracle_pruning/labels")
    p.add_argument("--baseline_glob", default="*action_attention*/*.jsonl")
    p.add_argument(
        "--v1_label_dir",
        default="outputs/causal_pruning_v1_self_action_labels_full",
    )
    p.add_argument(
        "--v3mix_label_dir",
        default="outputs/causal_pruning_v3_mixed_self_residual_labels",
    )
    p.add_argument("--rlds_root", default="data/modified_libero_rlds")
    p.add_argument("--baseline_score_key", default="action_attention_scores",
                   help="Score key in v1 labels for FastV-style baseline (action_attention_scores or vl_semantic_attention_scores).")
    p.add_argument("--panel_size", type=int, default=224)
    p.add_argument("--mask_alpha", type=float, default=0.72)
    p.add_argument("--candidate_limit", type=int, default=160)
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args()


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT = load_font(22, False)
FONT_BOLD = load_font(22, True)
FONT_SMALL = load_font(18, False)


def clean_filename(instruction: str, used: Counter[str]) -> str:
    text = instruction.strip().lower()
    text = re.sub(r"[\\/:,;\"'`!?()\[\]{}<>|]+", "", text)
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        text = "sample"
    text = text[:180].rstrip("_")
    used[text] += 1
    if used[text] > 1:
        text = f"{text}_{used[text]:02d}"
    return f"{text}.png"


def grid_shape(n: int) -> tuple[int, int]:
    h = int(round(np.sqrt(max(1, n))))
    w = int(np.ceil(n / max(1, h)))
    if h * w < n:
        h += 1
    return h, w


def token_boxes(width: int, height: int, n: int):
    gh, gw = grid_shape(n)
    for idx in range(n):
        r, c = divmod(idx, gw)
        x0 = int(round(c * width / gw))
        x1 = int(round((c + 1) * width / gw))
        y0 = int(round(r * height / gh))
        y1 = int(round((r + 1) * height / gh))
        yield idx, x0, y0, x1, y1


def pruning_mask(img: Image.Image, keep: np.ndarray, alpha: float) -> Image.Image:
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    dark = (38, 38, 38, int(255 * alpha))
    for idx, x0, y0, x1, y1 in token_boxes(base.width, base.height, int(keep.size)):
        if not bool(keep[idx]):
            draw.rectangle((x0, y0, max(x0, x1), max(y0, y1)), fill=dark)
    return Image.alpha_composite(base, overlay).convert("RGB")


def openvla_crop(img: Image.Image, size: int) -> Image.Image:
    """Match the existing OpenVLA visualization preprocessing path."""
    img = img.convert("RGB")
    if img.size != (224, 224):
        img = img.resize((224, 224), Image.Resampling.LANCZOS)
    side = int(round(224 * np.sqrt(0.9)))
    left = (224 - side) // 2
    top = (224 - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((224, 224), Image.Resampling.BICUBIC)
    if size != 224:
        img = img.resize((size, size), Image.Resampling.BICUBIC)
    return img


def record_key_from_label(rec: dict[str, Any]) -> tuple[str, int, int, int]:
    return (str(rec["suite"]), int(rec["task_id"]), int(rec["episode_index"]), int(rec["step_index"]))


def record_key_from_rollout(rec: dict[str, Any]) -> tuple[str, int, int, int]:
    md = rec.get("metadata") or {}
    return (str(md["suite"]), int(md["task_id"]), int(md["episode_idx"]), int(md["env_t"]))


def read_pickle(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as f:
        return pickle.load(f)


def load_v_labels(root: Path) -> dict[tuple[str, int, int, int], dict[str, Any]]:
    out: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    for suite in SUITES:
        path = root / f"gradient_labels_{suite}.pkl"
        if not path.exists():
            continue
        for rec in read_pickle(path):
            out[record_key_from_label(rec)] = rec
    return out


def suite_quantiles(v2: dict[tuple[str, int, int, int], dict[str, Any]]) -> dict[str, tuple[float, float]]:
    by_suite: dict[str, list[float]] = defaultdict(list)
    for key, rec in v2.items():
        by_suite[key[0]].append(float(rec.get("objective_value", 0.0)))
    q: dict[str, tuple[float, float]] = {}
    for suite, vals in by_suite.items():
        arr = np.asarray(vals, dtype=np.float32)
        q[suite] = (float(np.quantile(arr, 0.50)), float(np.quantile(arr, 0.90)))
    return q


def load_baseline_records(root: Path, glob_pat: str) -> dict[tuple[str, int, int, int], dict[str, Any]]:
    records: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    for path in sorted(root.rglob(glob_pat)):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = record_key_from_rollout(rec)
                if key not in records:
                    rec["_source_path"] = str(path)
                    records[key] = rec
    return records


def compute_ours_scores(v1: dict[str, Any], v2: dict[str, Any], quantiles: dict[str, tuple[float, float]]) -> tuple[np.ndarray, dict[str, float]]:
    suite = str(v1["suite"])
    q50, q90 = quantiles.get(suite, (0.0, 1.0))
    mixed, info = mixed_scores(
        np.asarray(v1["causal_scores_raw"], dtype=np.float32),
        np.asarray(v2["causal_scores_raw"], dtype=np.float32),
        float(v2.get("objective_value", 0.0)),
        q50,
        q90,
        lambda_max=0.3,
        mid_weight=0.2,
        outlier_weight=0.05,
    )
    return np.asarray(mixed, dtype=np.float32).reshape(-1), info


def score_sharpness(scores: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float32).reshape(-1)
    if s.size < 4:
        return 0.0
    k = max(1, int(round(s.size * 0.1)))
    top = np.partition(s, -k)[-k:]
    return float(top.mean() - s.mean())


def build_candidates(
    baseline: dict[tuple[str, int, int, int], dict[str, Any]],
    v1: dict[tuple[str, int, int, int], dict[str, Any]],
    v2: dict[tuple[str, int, int, int], dict[str, Any]],
    quantiles: dict[str, tuple[float, float]],
    limit: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key, base_rec in baseline.items():
        if key not in v1 or key not in v2:
            continue
        try:
            base_scores = np.asarray(base_rec["scores_raw"], dtype=np.float32).reshape(-1)
            ours_scores, mix_info = compute_ours_scores(v1[key], v2[key], quantiles)
        except Exception:
            continue
        if base_scores.size != ours_scores.size or base_scores.size % 2 != 0:
            continue
        rec = v1[key]
        instruction = str(rec.get("instruction") or base_rec.get("instruction") or "")
        rel = float(rec.get("sample_rank_in_episode", 0)) / max(1.0, float(rec.get("samples_per_episode", 1) - 1))
        mid_bonus = 1.0 - abs(rel - 0.65)
        quality = score_sharpness(base_scores) + score_sharpness(ours_scores) + 0.08 * mid_bonus
        grouped[instruction].append(
            {
                "key": key,
                "instruction": instruction,
                "label_rec": rec,
                "v2_rec": v2[key],
                "baseline_rec": base_rec,
                "baseline_scores": base_scores,
                "ours_scores": ours_scores,
                "mix_info": mix_info,
                "quality": quality,
            }
        )
    chosen = []
    for instruction, rows in grouped.items():
        rows.sort(key=lambda x: x["quality"], reverse=True)
        chosen.append(rows[0])
    suite_order = {s: i for i, s in enumerate(SUITES)}
    chosen.sort(key=lambda x: (-x["quality"], suite_order.get(x["key"][0], 99), x["instruction"]))
    # Keep enough headroom so missing RLDS images do not stop the run.
    return chosen[: max(limit, 1)]


class RldsImageReader:
    def __init__(self, root: Path, panel_size: int):
        self.root = root
        self.panel_size = int(panel_size)
        self.cache: dict[tuple[str, int, int], list[Image.Image]] = {}

    def _suite_path(self, suite: str) -> Path:
        return self.root / f"{suite}_no_noops" / "1.0.0"

    def get(self, suite: str, episode_index: int, step_index: int) -> list[Image.Image]:
        key = (suite, int(episode_index), int(step_index))
        if key in self.cache:
            return self.cache[key]
        ds_path = self._suite_path(suite)
        if not ds_path.exists():
            raise FileNotFoundError(ds_path)
        episode_counter = 0
        for tfrecord_path in sorted(ds_path.glob("*.tfrecord-*")):
            for raw in tfrecord_iterator(str(tfrecord_path), None):
                if episode_counter == int(episode_index):
                    ex = example_pb2.Example()
                    ex.ParseFromString(bytes(raw))
                    fd = extract_feature_dict(ex.features, None, None)
                    agent = fd["steps/observation/image"]
                    wrist = fd["steps/observation/wrist_image"]
                    if int(step_index) >= len(agent) or int(step_index) >= len(wrist):
                        raise IndexError(f"{suite} episode={episode_index} step={step_index} out of range")
                    imgs = [
                        openvla_crop(Image.open(io.BytesIO(bytes(agent[int(step_index)]))), self.panel_size),
                        openvla_crop(Image.open(io.BytesIO(bytes(wrist[int(step_index)]))), self.panel_size),
                    ]
                    self.cache[key] = imgs
                    return imgs
                episode_counter += 1
        raise IndexError(f"{suite} episode={episode_index} not found after {episode_counter} episodes")


def keep_masks(scores: np.ndarray, prune_rates: tuple[float, ...], selector: str) -> dict[float, np.ndarray]:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    cam_ids = make_cam_ids(scores.size, 2)
    out = {}
    for prune in prune_rates:
        keep_ratio = 1.0 - float(prune)
        if selector == "ours":
            mask = view_adaptive_mask(scores, keep_ratio, cam_ids, min_budget_share=0.40, max_budget_share=0.60)
        else:
            mask = topk_mask(scores, keep_ratio, cam_ids=cam_ids, per_camera=True)
        out[float(prune)] = np.asarray(mask, dtype=bool)
    return out


def paste_center(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.ImageFont, fill=(20, 20, 20)) -> None:
    x, y = xy
    box = draw.textbbox((0, 0), text, font=font)
    draw.text((x - (box[2] - box[0]) / 2, y), text, font=font, fill=fill)


def render_panel(
    images: list[Image.Image],
    baseline_masks: dict[float, np.ndarray],
    ours_masks: dict[float, np.ndarray],
    baseline_name: str,
    alpha: float,
) -> Image.Image:
    panel = images[0].width
    left = 148
    gap = 9
    top = 70
    row_gap = 12
    cols = 9
    width = left + cols * panel + (cols - 1) * gap + 12
    height = top + 2 * panel + row_gap + 12
    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    titles = ["Original"] + [f"{baseline_name}\n{int(p * 100)}%" for p in PRUNE_RATES] + [f"Ours\n{int(p * 100)}%" for p in PRUNE_RATES]
    for c, title in enumerate(titles):
        x = left + c * (panel + gap) + panel // 2
        lines = title.split("\n")
        if len(lines) == 1:
            paste_center(draw, (x, 25), lines[0], FONT_BOLD)
        else:
            paste_center(draw, (x, 14), lines[0], FONT_BOLD)
            paste_center(draw, (x, 40), lines[1], FONT_SMALL)

    for r, view in enumerate(VIEW_NAMES):
        y = top + r * (panel + row_gap)
        row_center = y + panel // 2 - 12
        draw.text((14, row_center), view, font=FONT_BOLD, fill=(20, 20, 20))
        x0 = left
        sheet.paste(images[r], (x0, y))
        col = 1
        for prune in PRUNE_RATES:
            mask = baseline_masks[float(prune)]
            local = mask[: mask.size // 2] if r == 0 else mask[mask.size // 2 :]
            sheet.paste(pruning_mask(images[r], local, alpha), (left + col * (panel + gap), y))
            col += 1
        for prune in PRUNE_RATES:
            mask = ours_masks[float(prune)]
            local = mask[: mask.size // 2] if r == 0 else mask[mask.size // 2 :]
            sheet.paste(pruning_mask(images[r], local, alpha), (left + col * (panel + gap), y))
            col += 1
    return sheet


def write_index(out_dir: Path, rows: list[dict[str, Any]], skipped: list[dict[str, str]]) -> None:
    (out_dir / "index.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = [
        "instruction",
        "filename",
        "suite",
        "task_id",
        "episode_index",
        "step_index",
        "baseline_method",
        "baseline_score_source",
        "ours_method",
        "baseline_record_path",
        "v1_label_dir",
        "v2_label_dir",
        "rlds_path",
    ]
    with (out_dir / "index.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    (out_dir / "skipped.json").write_text(json.dumps(skipped, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    v1_root = Path(args.v1_label_dir)
    v3mix_root = Path(args.v3mix_label_dir)
    print(f"[load] v1 labels: {v1_root}")
    v1 = load_v_labels(v1_root)
    print(f"[load] v3mix labels: {v3mix_root}")
    v3mix = load_v_labels(v3mix_root)
    baseline_key = args.baseline_score_key

    # Build candidates: deduplicate by instruction, one best per instruction,
    # then select diverse samples across suites.
    by_instr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key, v3_rec in v3mix.items():
        if key not in v1:
            continue
        v1_rec = v1[key]
        base_scores = np.asarray(v1_rec.get(baseline_key, []), dtype=np.float32).reshape(-1)
        ours_scores = np.asarray(v3_rec.get("causal_scores_raw", []), dtype=np.float32).reshape(-1)
        if base_scores.size < 512 or ours_scores.size < 512:
            continue
        if base_scores.size != ours_scores.size:
            continue
        instruction = str(v1_rec.get("instruction", ""))
        quality = score_sharpness(base_scores) + score_sharpness(ours_scores)
        by_instr[instruction].append({
            "key": key,
            "instruction": instruction,
            "label_rec": v1_rec,
            "v3_rec": v3_rec,
            "baseline_scores": base_scores,
            "ours_scores": ours_scores,
            "quality": quality,
        })
    # One best per instruction
    candidates: list[dict[str, Any]] = []
    for instruction, entries in by_instr.items():
        entries.sort(key=lambda x: x["quality"], reverse=True)
        candidates.append(entries[0])
    # Diversify across suites: interleave suites, sort by quality within each
    suite_order = {s: i for i, s in enumerate(SUITES)}
    candidates.sort(key=lambda x: (suite_order.get(x["key"][0], 99), -x["quality"]))
    candidates = candidates[:int(args.candidate_limit)]
    print(f"[select] {len(candidates)} candidates from {len(by_instr)} unique instructions")

    reader = RldsImageReader(Path(args.rlds_root), args.panel_size)
    used_names: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for cand in candidates:
        if len(rows) >= int(args.num_samples):
            break
        suite, task_id, episode_index, step_index = cand["key"]
        try:
            images = reader.get(suite, episode_index, step_index)
            baseline_masks = keep_masks(cand["baseline_scores"], PRUNE_RATES, "baseline")
            ours_masks = keep_masks(cand["ours_scores"], PRUNE_RATES, "ours")
            fig = render_panel(images, baseline_masks, ours_masks, args.baseline_display_name, float(args.mask_alpha))
            filename = clean_filename(cand["instruction"], used_names)
            fig.save(out_dir / filename, dpi=(300, 300))
            rows.append({
                "instruction": cand["instruction"],
                "filename": filename,
                "suite": suite,
                "task_id": task_id,
                "episode_index": episode_index,
                "step_index": step_index,
                "baseline_method": args.baseline_display_name,
                "baseline_score_source": f"v1 labels, key={baseline_key}",
                "ours_method": "V3mix causal_scores_raw + view-guarded budget selector",
                "baseline_record_path": str(v1_root),
                "v1_label_dir": str(v1_root),
                "v3mix_label_dir": str(v3mix_root),
                "rlds_path": str(Path(args.rlds_root) / f"{suite}_no_noops" / "1.0.0"),
                "num_vis_tokens": int(cand["baseline_scores"].size),
                "mix_info": {},
            })
            print(f"[ok] {len(rows):02d}/{args.num_samples} {filename}")
        except Exception as exc:
            skipped.append({
                "instruction": cand.get("instruction", ""),
                "suite": suite,
                "task_id": str(task_id),
                "episode_index": str(episode_index),
                "step_index": str(step_index),
                "reason": repr(exc),
            })
            print(f"[skip] {suite} task={task_id} ep={episode_index} step={step_index}: {exc}")

    write_index(out_dir, rows, skipped)
    if len(rows) < int(args.num_samples):
        raise SystemExit(f"Only generated {len(rows)} / {args.num_samples} complete figures; see {out_dir / 'skipped.json'}")
    print(f"[done] wrote {len(rows)} figures to {out_dir}")


if __name__ == "__main__":
    main()
