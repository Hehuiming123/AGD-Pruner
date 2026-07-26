#!/usr/bin/env python3
"""Extract abnormal-task RLDS images without importing torch.

This avoids a native-library crash seen when TensorFlow/RLDS is initialized in
the same process after torch.  The visualization script can then read these PNG
files directly and avoid RLDS entirely.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes  # noqa: E402


ABNORMAL_TASKS = {
    "libero_spatial": [5],
    "libero_object": [0, 8, 4],
    "libero_10": [4, 2, 6],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--label_dir",
        default="./outputs/openvla_oft_stageaware_v3mix_only_20260628_0605/labels/labels_v3mix",
    )
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument(
        "--output_dir",
        default="./outputs/anomaly_task_rlds_image_cache_20260630",
    )
    p.add_argument("--episodes_per_task", type=int, default=2)
    p.add_argument("--frames_per_episode", type=int, default=20)
    p.add_argument(
        "--records_jsonl",
        default="",
        help="Optional selector/diagnostic JSONL with suite/task_id/episode_index/step_index. "
        "When set, images are extracted exactly for those records and label pickle loading is skipped.",
    )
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


def pick_records(records: list[dict], max_frames: int) -> list[dict]:
    if len(records) <= max_frames:
        return list(records)
    idx = np.linspace(0, len(records) - 1, max_frames).round().astype(int)
    return [records[int(i)] for i in idx]


def load_jsonl_records(path: Path) -> list[dict]:
    rows = []
    seen = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (
                str(row.get("suite")),
                int(row.get("task_id", -1)),
                int(row.get("episode_index", -1)),
                int(row.get("step_index", -1)),
            )
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "suite": key[0],
                    "task_id": key[1],
                    "episode_index": key[2],
                    "step_index": key[3],
                }
            )
    return rows


def main() -> None:
    args = parse_args()
    label_dir = Path(args.label_dir)
    out = Path(args.output_dir)
    image_root = out / "images"
    image_root.mkdir(parents=True, exist_ok=True)
    manifest = []

    dataset_cache = {}
    episode_cache = {}

    def get_steps(suite: str, episode_index: int):
        key = (suite, int(episode_index))
        if key in episode_cache:
            return episode_cache[key]
        if suite not in dataset_cache:
            _, _, ds = iter_rlds_episodes(args.data_dir, suite)
            dataset_cache[suite] = ds
        for i, ep in enumerate(dataset_cache[suite]):
            if i == int(episode_index):
                episode_cache[key] = list(ep["steps"])
                return episode_cache[key]
        raise IndexError(f"missing episode {suite}:{episode_index}")

    if args.records_jsonl:
        records = load_jsonl_records(Path(args.records_jsonl))
    else:
        records = []
        for suite, task_ids in ABNORMAL_TASKS.items():
            grouped = group_by_task_episode(load_records(label_dir, suite))
            for task_id in task_ids:
                for ep in sorted(grouped.get(task_id, {}))[: int(args.episodes_per_task)]:
                    records.extend(pick_records(grouped[task_id][ep], int(args.frames_per_episode)))

    for rec in records:
        suite = str(rec["suite"])
        task_id = int(rec.get("task_id", -1))
        ep = int(rec["episode_index"])
        step = int(rec.get("step_index", 0))
        steps = get_steps(suite, ep)
        payload = extract_step_payload(steps[step])
        if payload is None:
            continue
        paths = []
        stem = f"{suite}_task{task_id:02d}_ep{ep:04d}_step{step:04d}"
        for cam_name, img in zip(["agentview", "wrist"], payload["images"][:2]):
            path = image_root / f"{stem}_{cam_name}.png"
            bgr = cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(path), bgr)
            paths.append(str(path))
        manifest.append(
            {
                "suite": suite,
                "task_id": task_id,
                "episode_index": int(ep),
                "step_index": int(step),
                "instruction": str(payload.get("instruction", rec.get("instruction", ""))),
                "images": paths,
            }
        )
        print(paths[0])

    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out / "manifest.json")


if __name__ == "__main__":
    main()
