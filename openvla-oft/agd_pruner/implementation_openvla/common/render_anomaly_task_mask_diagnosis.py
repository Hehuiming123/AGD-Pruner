#!/usr/bin/env python3
"""Render abnormal-task mask diagnostics for OpenVLA-OFT pruning.

This script is intentionally read-only with respect to label/eval artifacts. It
compares old uniform-label masks with the newer stage-aware masks on the same
suite/task/episode/step whenever possible, and also visualizes the current
stage-aware score under a mass/view-adaptive budget rule.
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

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.masks import make_cam_ids, topk_mask, view_adaptive_mask
from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes
from causal_pruning.common.guarded_selector import (
    GuardedSelectorConfig,
    _phase_view_budgets,
    phase_confidence_repair_mask,
    structure_context_repair_mask,
)


CAM_NAMES = ["agentview", "wrist"]
ABNORMAL_TASKS = {
    "libero_spatial": [5],
    "libero_object": [0, 8, 4],
    "libero_10": [4, 2, 6],
}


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
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--image_cache_dir", default="")
    p.add_argument(
        "--output_dir",
        default="./outputs/anomaly_task_mask_diagnosis_20260630",
    )
    p.add_argument("--keep_ratio", type=float, default=0.10)
    p.add_argument("--score_key", default="causal_scores_log1p_sum_norm")
    p.add_argument("--episodes_per_task", type=int, default=2)
    p.add_argument("--frames_per_episode", type=int, default=20)
    p.add_argument("--fps", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.72)
    p.add_argument("--view_min_budget_share", type=float, default=0.40)
    p.add_argument("--view_max_budget_share", type=float, default=0.60)
    p.add_argument("--enable_structure_repair", action="store_true", default=True)
    p.add_argument("--structure_min_prune_rate", type=float, default=0.85)
    p.add_argument("--structure_seed_ratio_low", type=float, default=0.92)
    p.add_argument("--structure_seed_ratio_high", type=float, default=0.74)
    p.add_argument("--structure_max_replace_low", type=float, default=0.04)
    p.add_argument("--structure_max_replace_high", type=float, default=0.18)
    p.add_argument("--structure_neighbor_radius", type=int, default=1)
    p.add_argument("--enable_phase_confidence_repair", action="store_true", default=True)
    p.add_argument("--phase_min_prune_rate", type=float, default=0.85)
    p.add_argument("--phase_conf_low_threshold", type=float, default=0.42)
    p.add_argument("--phase_conf_high_threshold", type=float, default=0.62)
    p.add_argument("--phase_diversity_grid", type=int, default=4)
    p.add_argument("--phase_candidate_pool_ratio", type=float, default=3.0)
    p.add_argument("--phase_diversity_replace_low", type=float, default=0.04)
    p.add_argument("--phase_diversity_replace_high", type=float, default=0.18)
    p.add_argument("--phase_wrist_min_approach", type=float, default=0.40)
    p.add_argument("--phase_wrist_min_grasp", type=float, default=0.55)
    p.add_argument("--phase_wrist_min_transport", type=float, default=0.48)
    p.add_argument("--phase_wrist_min_place", type=float, default=0.46)
    p.add_argument("--phase_wrist_max", type=float, default=0.68)
    p.add_argument(
        "--phase_enable_instruction_profile",
        action="store_true",
        help="Diagnostic only. Disabled by default so visualizations match the fixed phase/confidence safeguard.",
    )
    p.add_argument("--panel_width", type=int, default=256)
    return p.parse_args()


def load_records(label_dir: Path, suite: str) -> list[dict]:
    path = label_dir / f"gradient_labels_{suite}.pkl"
    if not path.exists():
        raise FileNotFoundError(path)
    # Some old label pickles were produced with NumPy 2.x and reference the
    # private numpy._core namespace.  The OpenVLA-OFT runtime commonly uses
    # NumPy 1.26, where the equivalent modules live under numpy.core.
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
    with path.open("rb") as f:
        return pickle.load(f)


def group_by_task_episode(records: list[dict]) -> dict[int, dict[int, list[dict]]]:
    grouped: dict[int, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        if "task_id" not in rec or "episode_index" not in rec:
            continue
        grouped[int(rec["task_id"])][int(rec["episode_index"])].append(rec)
    for task_map in grouped.values():
        for ep, items in task_map.items():
            task_map[ep] = sorted(items, key=lambda r: (int(r.get("step_index", 0)), int(r.get("sample_rank_in_episode", 0))))
    return grouped


class RLDSCache:
    def __init__(self, data_dir: str, image_cache_dir: str = ""):
        self.data_dir = data_dir
        self.image_cache_dir = Path(image_cache_dir) if image_cache_dir else None
        self._image_manifest = {}
        if self.image_cache_dir:
            manifest = self.image_cache_dir / "manifest.json"
            if manifest.exists():
                for item in json.loads(manifest.read_text(encoding="utf-8")):
                    key = (
                        str(item["suite"]),
                        int(item["task_id"]),
                        int(item["episode_index"]),
                        int(item["step_index"]),
                    )
                    self._image_manifest[key] = item
        self._episodes: dict[tuple[str, int], list] = {}
        self._datasets: dict[str, object] = {}

    def _dataset(self, suite: str):
        if suite not in self._datasets:
            _, _, ds = iter_rlds_episodes(self.data_dir, suite)
            self._datasets[suite] = ds
        return self._datasets[suite]

    def steps(self, suite: str, episode_index: int) -> list:
        key = (suite, int(episode_index))
        if key not in self._episodes:
            for i, ep in enumerate(self._dataset(suite)):
                if i == int(episode_index):
                    self._episodes[key] = list(ep["steps"])
                    break
        if key not in self._episodes:
            raise IndexError(f"Missing RLDS episode {suite}:{episode_index}")
        return self._episodes[key]

    def image_pair(self, rec: dict) -> tuple[list[np.ndarray], str]:
        cache_key = (
            str(rec.get("suite")),
            int(rec.get("task_id", -1)),
            int(rec.get("episode_index", -1)),
            int(rec.get("step_index", -1)),
        )
        cached = self._image_manifest.get(cache_key)
        if cached is not None:
            imgs = []
            for path in cached.get("images", [])[:2]:
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(path)
                imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if len(imgs) >= 2:
                return imgs, str(cached.get("instruction", rec.get("instruction", "")))
        if self.image_cache_dir:
            raise FileNotFoundError(
                f"Image cache miss for {cache_key}; refusing RLDS fallback because --image_cache_dir was set."
            )
        raw_images = rec.get("images")
        if raw_images is not None and len(raw_images) >= 2 and raw_images[0] is not None:
            imgs = []
            for raw in raw_images[:2]:
                arr = np.frombuffer(raw, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError("Failed to decode embedded JPEG image.")
                imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            return imgs, str(rec.get("instruction", rec.get("language_instruction", "")))
        steps = self.steps(str(rec["suite"]), int(rec["episode_index"]))
        payload = extract_step_payload(steps[int(rec["step_index"])])
        if payload is None:
            raise ValueError(f"Failed to decode RLDS payload for {rec['suite']} ep={rec['episode_index']} step={rec['step_index']}")
        return payload["images"], str(payload.get("instruction", rec.get("instruction", "")))


def pick_records(records: list[dict], max_frames: int) -> list[dict]:
    if len(records) <= max_frames:
        return list(records)
    idx = np.linspace(0, len(records) - 1, max_frames).round().astype(int)
    return [records[int(i)] for i in idx]


def nearest_record(records: list[dict], step: int) -> dict | None:
    if not records:
        return None
    return min(records, key=lambda r: abs(int(r.get("step_index", 0)) - int(step)))


def score_to_masks(rec: dict, keep_ratio: float, score_key: str, *, view_min: float, view_max: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = np.asarray(rec[score_key], dtype=np.float32).reshape(-1)
    cam_ids = make_cam_ids(scores.size, num_cams=2)
    topk = topk_mask(scores, keep_ratio, cam_ids=cam_ids, per_camera=True).astype(bool)
    view = view_adaptive_mask(scores, keep_ratio, cam_ids, min_budget_share=view_min, max_budget_share=view_max).astype(bool)
    return scores, topk, view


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


def select_with_budgets_np(scores: np.ndarray, cam_ids: np.ndarray, budgets: dict[int, int]) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    cam_ids = np.asarray(cam_ids).reshape(-1)
    mask = np.zeros(scores.size, dtype=bool)
    for cam in sorted(set(cam_ids.tolist())):
        idx = np.where(cam_ids == cam)[0]
        k = max(0, min(int(budgets.get(int(cam), 0)), int(idx.size)))
        if k <= 0:
            continue
        local = np.argpartition(-scores[idx], k - 1)[:k] if k < idx.size else np.arange(idx.size)
        mask[idx[local]] = True
    return mask


def phase_info_from_record(rec: dict, *, enable_instruction_profile: bool = False) -> dict:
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
    semantic_profile = "neutral"
    if enable_instruction_profile:
        instruction = str(rec.get("instruction", rec.get("language_instruction", "")) or "").lower()
        conservative_terms = ("basket", "both", "two ", "two_")
        structure_terms = ("microwave", "stove", "drawer", "cabinet", "door", "handle")
        if any(term in instruction for term in conservative_terms):
            semantic_profile = "multi_object_conservative"
        elif any(term in instruction for term in structure_terms):
            semantic_profile = "structure_fixture"
    return {
        "phase": phase,
        "phase_step": step,
        "phase_progress": progress,
        "phase_source": "visualization_step_progress",
        "semantic_profile": semantic_profile,
    }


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


def overlay_mask(img: np.ndarray, keep: np.ndarray, alpha: float) -> np.ndarray:
    out = img.copy()
    overlay = out.copy()
    for idx, x0, y0, x1, y1 in token_boxes(out.shape[1], out.shape[0], keep.size):
        if not bool(keep[idx]):
            overlay[y0:y1, x0:x1] = np.array([48, 48, 48], dtype=np.uint8)
        else:
            cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (45, 220, 90), 1)
    return (alpha * overlay.astype(np.float32) + (1.0 - alpha) * out.astype(np.float32)).astype(np.uint8)


def overlay_diff(img: np.ndarray, old_keep: np.ndarray, stage_keep: np.ndarray, alpha: float) -> np.ndarray:
    out = img.copy()
    overlay = out.copy()
    old_keep = old_keep.astype(bool)
    stage_keep = stage_keep.astype(bool)
    both_prune = (~old_keep) & (~stage_keep)
    old_only = old_keep & (~stage_keep)
    stage_only = (~old_keep) & stage_keep
    both_keep = old_keep & stage_keep
    for idx, x0, y0, x1, y1 in token_boxes(out.shape[1], out.shape[0], old_keep.size):
        if both_prune[idx]:
            overlay[y0:y1, x0:x1] = np.array([55, 55, 55], dtype=np.uint8)
        elif old_only[idx]:
            overlay[y0:y1, x0:x1] = np.array([235, 52, 52], dtype=np.uint8)
        elif stage_only[idx]:
            overlay[y0:y1, x0:x1] = np.array([55, 120, 245], dtype=np.uint8)
        elif both_keep[idx]:
            cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (45, 220, 90), 1)
    return (alpha * overlay.astype(np.float32) + (1.0 - alpha) * out.astype(np.float32)).astype(np.uint8)


def put_label(img: np.ndarray, text: str) -> np.ndarray:
    h, w = img.shape[:2]
    bar = np.full((28, w, 3), 248, dtype=np.uint8)
    cv2.putText(bar, text[:34], (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 20, 20), 1, cv2.LINE_AA)
    return np.concatenate([bar, img], axis=0)


def resize(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == width:
        return img
    height = int(round(h * width / max(1, w)))
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def add_text_bar(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    h, w = frame.shape[:2]
    bar_h = 24 + 19 * len(lines)
    canvas = np.full((h + bar_h, w, 3), 246, dtype=np.uint8)
    canvas[:h] = frame
    y = h + 22
    for line in lines:
        cv2.putText(canvas, line[:180], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
        y += 19
    return canvas


def mask_stats(mask: np.ndarray) -> str:
    per = mask.size // 2
    return f"{int(mask[:per].sum())}/{per}, {int(mask[per:].sum())}/{per}"


def build_frame(
    *,
    stage_rec: dict,
    old_rec: dict | None,
    cache: RLDSCache,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict]:
    imgs, instr = cache.image_pair(stage_rec)
    stage_scores, stage_topk, stage_view = score_to_masks(
        stage_rec,
        args.keep_ratio,
        args.score_key,
        view_min=args.view_min_budget_share,
        view_max=args.view_max_budget_share,
    )
    struct_cfg = GuardedSelectorConfig(
        enable_structure_repair=bool(args.enable_structure_repair),
        enable_phase_confidence_repair=bool(args.enable_phase_confidence_repair),
        structure_min_prune_rate=float(args.structure_min_prune_rate),
        structure_seed_ratio_low=float(args.structure_seed_ratio_low),
        structure_seed_ratio_high=float(args.structure_seed_ratio_high),
        structure_max_replace_low=float(args.structure_max_replace_low),
        structure_max_replace_high=float(args.structure_max_replace_high),
        structure_neighbor_radius=int(args.structure_neighbor_radius),
        base_budget_policy="view_adaptive",
        view_min_budget_share=float(args.view_min_budget_share),
        view_max_budget_share=float(args.view_max_budget_share),
        phase_min_prune_rate=float(args.phase_min_prune_rate),
        phase_conf_low_threshold=float(args.phase_conf_low_threshold),
        phase_conf_high_threshold=float(args.phase_conf_high_threshold),
        phase_diversity_grid=int(args.phase_diversity_grid),
        phase_candidate_pool_ratio=float(args.phase_candidate_pool_ratio),
        phase_diversity_replace_low=float(args.phase_diversity_replace_low),
        phase_diversity_replace_high=float(args.phase_diversity_replace_high),
        phase_wrist_min_approach=float(args.phase_wrist_min_approach),
        phase_wrist_min_grasp=float(args.phase_wrist_min_grasp),
        phase_wrist_min_transport=float(args.phase_wrist_min_transport),
        phase_wrist_min_place=float(args.phase_wrist_min_place),
        phase_wrist_max=float(args.phase_wrist_max),
    )
    cam_ids = make_cam_ids(stage_scores.size, num_cams=2)
    positions = synthetic_positions(stage_scores.size, num_cams=2)
    stage_struct, struct_info = structure_context_repair_mask(
        stage_view,
        stage_scores,
        args.keep_ratio,
        cam_ids,
        positions,
        config=struct_cfg,
    )
    phase_info = phase_info_from_record(
        stage_rec,
        enable_instruction_profile=bool(args.phase_enable_instruction_profile),
    )
    phase_budgets, phase_view_info = _phase_view_budgets(
        stage_scores,
        cam_ids,
        int(stage_view.sum()),
        phase_info=phase_info,
        config=struct_cfg,
        confidence=None,
    )
    stage_phase_base = select_with_budgets_np(stage_scores, cam_ids, phase_budgets)
    stage_phase, phase_repair_info = phase_confidence_repair_mask(
        stage_phase_base,
        stage_scores,
        args.keep_ratio,
        cam_ids,
        positions,
        phase_info=phase_info,
        config=struct_cfg,
    )
    phase_repair_info.update(phase_view_info)
    if old_rec is not None and args.score_key in old_rec:
        _, old_topk, _ = score_to_masks(
            old_rec,
            args.keep_ratio,
            args.score_key,
            view_min=args.view_min_budget_share,
            view_max=args.view_max_budget_share,
        )
        old_step = int(old_rec.get("step_index", -1))
    else:
        old_topk = np.zeros_like(stage_topk, dtype=bool)
        old_step = -1

    per = stage_topk.size // 2
    rows = []
    for cam, cam_name in enumerate(CAM_NAMES):
        lo, hi = cam * per, (cam + 1) * per
        img = resize(imgs[cam], args.panel_width)
        panels = [
            put_label(img.copy(), f"{cam_name} observation"),
            put_label(overlay_mask(img, old_topk[lo:hi], args.alpha), "old pure20 top-k"),
            put_label(overlay_mask(img, stage_topk[lo:hi], args.alpha), "stage-aware top-k"),
            put_label(overlay_mask(img, stage_view[lo:hi], args.alpha), "stage mass/view-adapt"),
            put_label(overlay_mask(img, stage_struct[lo:hi], args.alpha), "stage structure-repair"),
            put_label(overlay_mask(img, stage_phase[lo:hi], args.alpha), "fixed phase safeguard"),
            put_label(overlay_diff(img, old_topk[lo:hi], stage_topk[lo:hi], args.alpha), "diff: red old / blue stage"),
        ]
        rows.append(np.concatenate(panels, axis=1))
    frame = np.concatenate(rows, axis=0)
    iou = float((old_topk & stage_topk).sum() / max(1, (old_topk | stage_topk).sum()))
    view_iou = float((stage_view & stage_topk).sum() / max(1, (stage_view | stage_topk).sum()))
    struct_iou = float((stage_struct & stage_view).sum() / max(1, (stage_struct | stage_view).sum()))
    phase_iou = float((stage_phase & stage_view).sum() / max(1, (stage_phase | stage_view).sum()))
    meta = {
        "suite": stage_rec["suite"],
        "task_id": int(stage_rec.get("task_id", -1)),
        "episode_index": int(stage_rec["episode_index"]),
        "stage_step": int(stage_rec["step_index"]),
        "old_step": old_step,
        "sampling_reason": str(stage_rec.get("sampling_reason", "")),
        "instruction": instr,
        "old_stage_iou": iou,
        "stage_topk_viewadaptive_iou": view_iou,
        "stage_view_structure_iou": struct_iou,
        "stage_view_phase_iou": phase_iou,
        "structure_replaced": int(struct_info.get("structure_replaced", 0)),
        "phase_replaced": int(phase_repair_info.get("structure_replaced", 0)) + int(phase_repair_info.get("phase_diversity_replaced", 0)),
        "phase_info": phase_repair_info,
        "structure_info": struct_info,
        "old_keep_agent_wrist": mask_stats(old_topk),
        "stage_topk_keep_agent_wrist": mask_stats(stage_topk),
        "stage_view_keep_agent_wrist": mask_stats(stage_view),
        "stage_structure_keep_agent_wrist": mask_stats(stage_struct),
        "stage_phase_keep_agent_wrist": mask_stats(stage_phase),
    }
    lines = [
        f"{meta['suite']} task={meta['task_id']} ep={meta['episode_index']} stage_step={meta['stage_step']} old_nearest_step={meta['old_step']} keep={args.keep_ratio:.2f}",
        f"reason={meta['sampling_reason']} | old-stage IoU={iou:.3f} | topk-view IoU={view_iou:.3f} | view-struct IoU={struct_iou:.3f} | view-phase IoU={phase_iou:.3f}",
        f"kept old={meta['old_keep_agent_wrist']} | topk={meta['stage_topk_keep_agent_wrist']} | view={meta['stage_view_keep_agent_wrist']} | struct={meta['stage_structure_keep_agent_wrist']} | phase={meta['stage_phase_keep_agent_wrist']} | phase={phase_repair_info.get('phase')} mode={phase_repair_info.get('phase_confidence_mode')} conf={phase_repair_info.get('confidence', 0):.2f}",
        f"instruction: {instr}",
    ]
    return add_text_bar(frame, lines), meta


def write_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8)
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()


def main() -> None:
    args = parse_args()
    old_dir = Path(args.old_label_dir)
    stage_dir = Path(args.stage_label_dir)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    cache = RLDSCache(args.data_dir, args.image_cache_dir)
    all_meta = []
    cards = []

    for suite, task_ids in ABNORMAL_TASKS.items():
        old_group = group_by_task_episode(load_records(old_dir, suite))
        stage_group = group_by_task_episode(load_records(stage_dir, suite))
        for task_id in task_ids:
            ep_map = stage_group.get(task_id, {})
            chosen_eps = sorted(ep_map)[: args.episodes_per_task]
            for ep in chosen_eps:
                stage_records = pick_records(ep_map[ep], args.frames_per_episode)
                old_records = old_group.get(task_id, {}).get(ep, [])
                frames = []
                metas = []
                sample_dir = out_root / suite / f"task_{task_id:02d}" / f"episode_{ep:04d}"
                png_dir = sample_dir / "frames"
                png_dir.mkdir(parents=True, exist_ok=True)
                for i, stage_rec in enumerate(stage_records):
                    stage_rec = dict(stage_rec)
                    stage_rec["_episode_max_step"] = max(int(r.get("step_index", 0)) for r in ep_map[ep])
                    old_rec = nearest_record(old_records, int(stage_rec.get("step_index", 0)))
                    frame, meta = build_frame(stage_rec=stage_rec, old_rec=old_rec, cache=cache, args=args)
                    png_path = png_dir / f"frame_{i:02d}_step{int(stage_rec['step_index']):04d}.png"
                    imageio.imwrite(png_path, frame)
                    frames.append(frame)
                    metas.append(meta)
                if frames:
                    video_path = sample_dir / f"{suite}_task{task_id:02d}_ep{ep:04d}_p90_mask_diagnosis.mp4"
                    write_video(video_path, frames, args.fps)
                    meta_path = sample_dir / "mask_diagnosis_summary.json"
                    meta_path.write_text(json.dumps(metas, ensure_ascii=False, indent=2), encoding="utf-8")
                    all_meta.extend(metas)
                    first_png = next(png_dir.glob("frame_*.png"))
                    cards.append(
                        "<section>"
                        f"<h2>{html.escape(suite)} task {task_id} episode {ep}</h2>"
                        f"<p>{html.escape(metas[0].get('instruction', ''))}</p>"
                        f"<p><a href='{html.escape(str(video_path.relative_to(out_root)))}'>video</a> | "
                        f"<a href='{html.escape(str(meta_path.relative_to(out_root)))}'>summary json</a></p>"
                        f"<img src='{html.escape(str(first_png.relative_to(out_root)))}' width='1400'>"
                        "</section>"
                    )
                    print(video_path)

    aggregate = {
        "old_label_dir": str(old_dir),
        "stage_label_dir": str(stage_dir),
        "keep_ratio": float(args.keep_ratio),
        "prune_rate": float(1.0 - args.keep_ratio),
        "score_key": args.score_key,
        "view_adaptive": {
            "min_budget_share": float(args.view_min_budget_share),
            "max_budget_share": float(args.view_max_budget_share),
        },
        "num_frames": len(all_meta),
        "mean_old_stage_iou": float(np.mean([m["old_stage_iou"] for m in all_meta])) if all_meta else None,
        "mean_stage_topk_viewadaptive_iou": float(np.mean([m["stage_topk_viewadaptive_iou"] for m in all_meta])) if all_meta else None,
        "mean_stage_view_structure_iou": float(np.mean([m["stage_view_structure_iou"] for m in all_meta])) if all_meta else None,
        "mean_stage_view_phase_iou": float(np.mean([m["stage_view_phase_iou"] for m in all_meta])) if all_meta else None,
        "mean_structure_replaced": float(np.mean([m["structure_replaced"] for m in all_meta])) if all_meta else None,
        "mean_phase_replaced": float(np.mean([m["phase_replaced"] for m in all_meta])) if all_meta else None,
        "frames": all_meta,
    }
    (out_root / "aggregate_summary.json").write_text(json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "index.html").write_text(
        "<html><head><meta charset='utf-8'><style>body{font-family:Arial,sans-serif;margin:24px}"
        "section{margin-bottom:34px} img{border:1px solid #ddd}</style></head><body>"
        "<h1>Abnormal Task Mask Diagnosis, P90</h1>"
        "<p>Columns: observation, old pure20 top-k, current stage-aware top-k, current stage-aware mass/view-adaptive, stage structure-repair, fixed phase safeguard, diff. "
        "In the diff panel, red = old keeps but stage prunes; blue = stage keeps but old prunes; gray = both prune; green outline = both keep.</p>"
        f"<p>Mean old-stage IoU: {aggregate['mean_old_stage_iou']}; "
        f"Mean stage topk vs view-adaptive IoU: {aggregate['mean_stage_topk_viewadaptive_iou']}; "
        f"Mean view vs structure IoU: {aggregate['mean_stage_view_structure_iou']}; "
        f"Mean view vs phase IoU: {aggregate['mean_stage_view_phase_iou']}; "
        f"Mean structure replacements: {aggregate['mean_structure_replaced']}; "
        f"Mean phase replacements: {aggregate['mean_phase_replaced']}</p>"
        + "\n".join(cards)
        + "</body></html>",
        encoding="utf-8",
    )
    print(out_root / "index.html")
    print(out_root / "aggregate_summary.json")


if __name__ == "__main__":
    main()
