#!/usr/bin/env python3
"""Render old-score masks vs stage-aware fixed phase safeguard masks.

The figure layout mirrors the paper-style pruning-mask diagnostic:

  rows: old/pure20 agentview, old/pure20 wrist,
        stage+phase agentview, stage+phase wrist
  cols: risk map, P30, P50, P70, P90

P30 means pruning 30%, i.e. keep ratio 70%.
"""

from __future__ import annotations

import argparse
import html
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.guarded_selector import (  # noqa: E402
    GuardedSelectorConfig,
    _phase_view_budgets,
    phase_confidence_repair_mask,
)
from causal_pruning.common.masks import make_cam_ids, topk_mask, view_adaptive_mask  # noqa: E402


ABNORMAL_TASKS = {
    "libero_spatial": [5],
    "libero_object": [0, 8, 4],
    "libero_10": [4, 2, 6],
}
CAM_NAMES = ["agentview", "wrist"]
PRUNE_SPECS = [("P30", 0.70), ("P50", 0.50), ("P70", 0.30), ("P90", 0.10)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--old_label_dir",
        default="./outputs/causal_pruning_v3_mixed_self_residual_labels",
    )
    p.add_argument(
        "--stage_label_dir",
        default="./outputs/openvla_oft_stageaware_v3mix_only_20260628_0605/labels/labels_v3mix",
    )
    p.add_argument(
        "--image_cache_dir",
        default="./outputs/anomaly_task_rlds_image_cache_fixed_phase_20260630",
    )
    p.add_argument(
        "--output_dir",
        default="./outputs/prune_rate_old_vs_phase_safeguard_20260630",
    )
    p.add_argument("--score_key", default="causal_scores_log1p_sum_norm")
    p.add_argument("--episodes_per_task", type=int, default=2)
    p.add_argument("--frames_per_episode", type=int, default=6)
    p.add_argument("--panel_width", type=int, default=192)
    p.add_argument("--mask_alpha", type=float, default=0.74)
    p.add_argument("--heat_alpha", type=float, default=0.52)
    p.add_argument("--view_min_budget_share", type=float, default=0.40)
    p.add_argument("--view_max_budget_share", type=float, default=0.60)
    p.add_argument("--phase_diversity_replace_low", type=float, default=0.02)
    p.add_argument("--phase_diversity_replace_high", type=float, default=0.10)
    p.add_argument("--phase_wrist_min_approach", type=float, default=0.40)
    p.add_argument("--phase_wrist_min_grasp", type=float, default=0.52)
    p.add_argument("--phase_wrist_min_transport", type=float, default=0.46)
    p.add_argument("--phase_wrist_min_place", type=float, default=0.45)
    p.add_argument("--phase_wrist_max", type=float, default=0.64)
    return p.parse_args()


def load_records(label_dir: Path, suite: str) -> list[dict]:
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
    with (label_dir / f"gradient_labels_{suite}.pkl").open("rb") as f:
        return pickle.load(f)


def group_by_task_episode(records: list[dict]) -> dict[int, dict[int, list[dict]]]:
    grouped: dict[int, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        if "task_id" in rec and "episode_index" in rec:
            grouped[int(rec["task_id"])][int(rec["episode_index"])].append(rec)
    for task_map in grouped.values():
        for ep, items in task_map.items():
            task_map[ep] = sorted(items, key=lambda r: (int(r.get("step_index", 0)), int(r.get("sample_rank_in_episode", 0))))
    return grouped


def pick_records(records: list[dict], n: int) -> list[dict]:
    if len(records) <= n:
        return list(records)
    idx = np.linspace(0, len(records) - 1, n).round().astype(int)
    return [records[int(i)] for i in idx]


def nearest_record(records: list[dict], step: int) -> dict | None:
    if not records:
        return None
    return min(records, key=lambda r: abs(int(r.get("step_index", 0)) - int(step)))


def load_image_manifest(image_cache_dir: Path) -> dict[tuple[str, int, int, int], dict]:
    manifest = image_cache_dir / "manifest.json"
    out = {}
    for item in json.loads(manifest.read_text(encoding="utf-8")):
        key = (
            str(item["suite"]),
            int(item["task_id"]),
            int(item["episode_index"]),
            int(item["step_index"]),
        )
        out[key] = item
    return out


def read_images(manifest: dict, rec: dict) -> tuple[list[np.ndarray], str]:
    key = (
        str(rec["suite"]),
        int(rec["task_id"]),
        int(rec["episode_index"]),
        int(rec["step_index"]),
    )
    item = manifest[key]
    imgs = []
    for path in item["images"][:2]:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return imgs, str(item.get("instruction", rec.get("instruction", "")))


def token_boxes(width: int, height: int, n: int):
    gh = int(round(np.sqrt(max(1, n))))
    gw = int(np.ceil(n / max(1, gh)))
    if gh * gw < n:
        gh += 1
    for idx in range(n):
        y, x = divmod(idx, gw)
        x0 = int(round(x * width / gw))
        x1 = int(round((x + 1) * width / gw))
        y0 = int(round(y * height / gh))
        y1 = int(round((y + 1) * height / gh))
        yield idx, x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)


def resize(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == width:
        return img.copy()
    return cv2.resize(img, (width, int(round(h * width / max(1, w)))), interpolation=cv2.INTER_AREA)


def put_label(img: np.ndarray, text: str, *, bold: bool = False) -> np.ndarray:
    h, w = img.shape[:2]
    bar = np.full((30, w, 3), 248, dtype=np.uint8)
    cv2.putText(
        bar,
        text[:32],
        (6, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (18, 18, 18),
        2 if bold else 1,
        cv2.LINE_AA,
    )
    return np.concatenate([bar, img], axis=0)


def score_heatmap(img: np.ndarray, scores: np.ndarray, alpha: float) -> np.ndarray:
    out = img.copy()
    heat = np.zeros(out.shape[:2], dtype=np.float32)
    s = np.asarray(scores, dtype=np.float32).reshape(-1)
    s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.max(s) - np.min(s)) > 1e-8:
        s = (s - np.min(s)) / (np.max(s) - np.min(s))
    for idx, x0, y0, x1, y1 in token_boxes(out.shape[1], out.shape[0], s.size):
        heat[y0:y1, x0:x1] = float(s[idx])
    heat_u8 = np.clip(heat * 255, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    return (alpha * color.astype(np.float32) + (1.0 - alpha) * out.astype(np.float32)).astype(np.uint8)


def mask_overlay(img: np.ndarray, keep: np.ndarray, alpha: float) -> np.ndarray:
    out = img.copy()
    overlay = out.copy()
    keep = np.asarray(keep, dtype=bool).reshape(-1)
    for idx, x0, y0, x1, y1 in token_boxes(out.shape[1], out.shape[0], keep.size):
        if not bool(keep[idx]):
            overlay[y0:y1, x0:x1] = np.array([44, 44, 44], dtype=np.uint8)
    return (alpha * overlay.astype(np.float32) + (1.0 - alpha) * out.astype(np.float32)).astype(np.uint8)


def synthetic_positions(n_vis: int, num_cams: int = 2) -> np.ndarray:
    per = int(n_vis) // int(num_cams)
    pos = np.zeros((int(n_vis), 2), dtype=np.float32)
    for cam in range(int(num_cams)):
        lo = cam * per
        hi = (cam + 1) * per if cam < int(num_cams) - 1 else int(n_vis)
        n = max(1, hi - lo)
        gh = int(round(np.sqrt(n)))
        gw = int(np.ceil(n / max(1, gh)))
        if gh * gw < n:
            gh += 1
        for j in range(n):
            y, x = divmod(j, gw)
            pos[lo + j, 0] = (x + 0.5) / max(1, gw)
            pos[lo + j, 1] = (y + 0.5) / max(1, gh)
    return pos


def phase_info_from_record(rec: dict) -> dict:
    step = int(rec.get("step_index", 0))
    max_step = max(1, int(rec.get("_episode_max_step", max(step, 1))))
    progress = float(np.clip(step / max_step, 0.0, 1.0))
    if str(rec.get("sampling_reason", "")).startswith("tail") or progress >= 0.68:
        phase = "place"
    elif progress < 0.22:
        phase = "approach"
    elif progress < 0.48:
        phase = "grasp"
    else:
        phase = "transport"
    return {
        "phase": phase,
        "phase_step": step,
        "phase_progress": progress,
        "phase_source": "visualization_step_progress",
        "semantic_profile": "neutral",
    }


def select_with_budgets(scores: np.ndarray, cam_ids: np.ndarray, budgets: dict[int, int]) -> np.ndarray:
    mask = np.zeros(scores.size, dtype=bool)
    for cam in sorted(set(cam_ids.tolist())):
        idx = np.where(cam_ids == cam)[0]
        k = max(0, min(int(budgets.get(int(cam), 0)), int(idx.size)))
        if k <= 0:
            continue
        local = np.argpartition(-scores[idx], k - 1)[:k] if k < idx.size else np.arange(idx.size)
        mask[idx[local]] = True
    return mask


def old_mask(rec: dict, keep_ratio: float, score_key: str) -> np.ndarray:
    scores = np.asarray(rec[score_key], dtype=np.float32).reshape(-1)
    return topk_mask(scores, keep_ratio, make_cam_ids(scores.size, 2), per_camera=True).astype(bool)


def phase_mask(rec: dict, keep_ratio: float, score_key: str, args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    scores = np.asarray(rec[score_key], dtype=np.float32).reshape(-1)
    cam_ids = make_cam_ids(scores.size, 2)
    positions = synthetic_positions(scores.size, 2)
    cfg = GuardedSelectorConfig(
        enable_phase_confidence_repair=True,
        enable_structure_repair=False,
        base_budget_policy="view_adaptive",
        view_min_budget_share=float(args.view_min_budget_share),
        view_max_budget_share=float(args.view_max_budget_share),
        phase_min_prune_rate=0.0,
        phase_diversity_replace_low=float(args.phase_diversity_replace_low),
        phase_diversity_replace_high=float(args.phase_diversity_replace_high),
        phase_wrist_min_approach=float(args.phase_wrist_min_approach),
        phase_wrist_min_grasp=float(args.phase_wrist_min_grasp),
        phase_wrist_min_transport=float(args.phase_wrist_min_transport),
        phase_wrist_min_place=float(args.phase_wrist_min_place),
        phase_wrist_max=float(args.phase_wrist_max),
    )
    phase_info = phase_info_from_record(rec)
    budgets, view_info = _phase_view_budgets(scores, cam_ids, int(view_adaptive_mask(
        scores,
        keep_ratio,
        cam_ids,
        min_budget_share=float(args.view_min_budget_share),
        max_budget_share=float(args.view_max_budget_share),
    ).sum()), phase_info=phase_info, config=cfg, confidence=None)
    base = select_with_budgets(scores, cam_ids, budgets)
    mask, info = phase_confidence_repair_mask(base, scores, keep_ratio, cam_ids, positions, phase_info=phase_info, config=cfg)
    info.update(view_info)
    return mask.astype(bool), info


def build_figure(stage_rec: dict, old_rec: dict, imgs: list[np.ndarray], instr: str, args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    old_scores = np.asarray(old_rec[args.score_key], dtype=np.float32).reshape(-1)
    stage_scores = np.asarray(stage_rec[args.score_key], dtype=np.float32).reshape(-1)
    n = min(old_scores.size, stage_scores.size)
    per = n // 2
    old_scores = old_scores[:n]
    stage_scores = stage_scores[:n]

    old_masks = {name: old_mask(old_rec, keep, args.score_key)[:n] for name, keep in PRUNE_SPECS}
    stage_masks = {}
    infos = {}
    for name, keep in PRUNE_SPECS:
        m, info = phase_mask(stage_rec, keep, args.score_key, args)
        stage_masks[name] = m[:n]
        infos[name] = info

    rows = []
    row_labels = [
        ("old pure20 agentview", 0, "old"),
        ("old pure20 wrist", 1, "old"),
        ("new safeguard agentview", 0, "new"),
        ("new safeguard wrist", 1, "new"),
    ]
    for row_label, cam, method in row_labels:
        lo, hi = cam * per, (cam + 1) * per
        img = resize(imgs[cam], args.panel_width)
        if method == "old":
            scores = old_scores[lo:hi]
            masks = old_masks
            method_label = "Old score"
        else:
            scores = stage_scores[lo:hi]
            masks = stage_masks
            method_label = "New score"
        panels = [put_label(score_heatmap(img, scores, args.heat_alpha), f"{method_label} map", bold=True)]
        for name, _keep in PRUNE_SPECS:
            panels.append(put_label(mask_overlay(img, masks[name][lo:hi], args.mask_alpha), f"{name} mask", bold=True))
        row = np.concatenate(panels, axis=1)
        label_w = 166
        label = np.full((row.shape[0], label_w, 3), 250, dtype=np.uint8)
        cv2.putText(label, row_label[:22], (8, row.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (18, 18, 18), 1, cv2.LINE_AA)
        rows.append(np.concatenate([label, row], axis=1))
    grid = np.concatenate(rows, axis=0)
    title_h = 90
    canvas = np.full((grid.shape[0] + title_h, grid.shape[1], 3), 255, dtype=np.uint8)
    canvas[title_h:] = grid
    title = (
        f"{stage_rec['suite']} | task {int(stage_rec['task_id'])} | ep {int(stage_rec['episode_index'])} "
        f"| step {int(stage_rec['step_index'])}"
    )
    cv2.putText(canvas, title[:120], (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Instruction: {instr}"[:170], (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (35, 35, 35), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "Old = previous pure20 score/top-k; New = stage-aware Gate + fixed phase safeguard. Dark gray tokens are pruned.",
        (10, 77),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (70, 70, 70),
        1,
        cv2.LINE_AA,
    )
    meta = {
        "suite": stage_rec["suite"],
        "task_id": int(stage_rec["task_id"]),
        "episode_index": int(stage_rec["episode_index"]),
        "step_index": int(stage_rec["step_index"]),
        "instruction": instr,
        "old_step_index": int(old_rec.get("step_index", -1)),
        "new_phase_infos": infos,
        "token_counts": {
            name: {
                "old_kept": int(old_masks[name].sum()),
                "new_kept": int(stage_masks[name].sum()),
                "old_agent_wrist": [int(old_masks[name][:per].sum()), int(old_masks[name][per:].sum())],
                "new_agent_wrist": [int(stage_masks[name][:per].sum()), int(stage_masks[name][per:].sum())],
            }
            for name, _ in PRUNE_SPECS
        },
    }
    return canvas, meta


def main() -> None:
    args = parse_args()
    old_dir = Path(args.old_label_dir)
    stage_dir = Path(args.stage_label_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    img_manifest = load_image_manifest(Path(args.image_cache_dir))
    all_meta = []
    cards = []

    for suite, task_ids in ABNORMAL_TASKS.items():
        old_group = group_by_task_episode(load_records(old_dir, suite))
        stage_group = group_by_task_episode(load_records(stage_dir, suite))
        for task_id in task_ids:
            for ep in sorted(stage_group.get(task_id, {}))[: int(args.episodes_per_task)]:
                stage_records = pick_records(stage_group[task_id][ep], int(args.frames_per_episode))
                old_records = old_group.get(task_id, {}).get(ep, [])
                for rank, rec in enumerate(stage_records):
                    key = (suite, int(task_id), int(ep), int(rec.get("step_index", 0)))
                    if key not in img_manifest:
                        continue
                    rec = dict(rec)
                    rec["_episode_max_step"] = max(int(r.get("step_index", 0)) for r in stage_group[task_id][ep])
                    old_rec = nearest_record(old_records, int(rec.get("step_index", 0)))
                    if old_rec is None:
                        continue
                    imgs, instr = read_images(img_manifest, rec)
                    fig, meta = build_figure(rec, old_rec, imgs, instr, args)
                    sample_dir = out / suite / f"task_{task_id:02d}" / f"episode_{ep:04d}"
                    sample_dir.mkdir(parents=True, exist_ok=True)
                    png = sample_dir / f"rank{rank:02d}_step{int(rec['step_index']):04d}_old_vs_new_prune_rates.png"
                    imageio.imwrite(png, fig)
                    meta["png"] = str(png)
                    all_meta.append(meta)
                    if len(cards) < 80:
                        cards.append(
                            "<section>"
                            f"<h2>{html.escape(suite)} task {task_id} ep {ep} step {int(rec['step_index'])}</h2>"
                            f"<p>{html.escape(instr)}</p>"
                            f"<img src='{html.escape(str(png.relative_to(out)))}' width='1400'>"
                            "</section>"
                        )
                    print(png)

    summary = {
        "old_label_dir": str(old_dir),
        "stage_label_dir": str(stage_dir),
        "image_cache_dir": str(args.image_cache_dir),
        "num_figures": len(all_meta),
        "prune_specs": [{"name": name, "keep_ratio": keep, "prune_rate": 1.0 - keep} for name, keep in PRUNE_SPECS],
        "figures": all_meta,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "index.html").write_text(
        "<html><head><meta charset='utf-8'><style>body{font-family:Arial,sans-serif;margin:24px}"
        "section{margin-bottom:36px} img{border:1px solid #ddd;max-width:100%}</style></head><body>"
        "<h1>Old Pure20 vs Stage-Aware Fixed Phase Safeguard</h1>"
        "<p>Rows compare old/pure20 and the new non-learning safeguard. Columns show risk map and masks at P30/P50/P70/P90.</p>"
        + "\n".join(cards)
        + "</body></html>",
        encoding="utf-8",
    )
    print(out / "index.html")
    print(out / "summary.json")


if __name__ == "__main__":
    main()
