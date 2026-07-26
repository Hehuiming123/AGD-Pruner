#!/usr/bin/env python3
"""Reuse an existing feature cache and replace only the teacher scores.

The frozen OpenVLA-OFT token features are independent of the causal-label
variant.  When a new label set uses the same suite/episode/step sampling, this
script avoids recomputing vision/LLM-before features and creates a new cache by
strictly matching each cached sample to the new label record.
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.gate import normalized_teacher_scores


def install_numpy_pickle_compat():
    """Allow numpy-1.x environments to read pickles written by numpy-2.x.

    Some mixed-label files were produced in a shell whose default Python uses
    numpy 2.x.  Those pickles may reference ``numpy._core``; the OpenVLA-OFT
    runtime uses numpy 1.26, where the same implementation lives under
    ``numpy.core``.  Registering these aliases keeps the label bytes unchanged
    while making pickle loading deterministic in the training environment.
    """

    if not hasattr(np, "_core"):
        sys.modules.setdefault("numpy._core", np.core)
        sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
        sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_cache_dir", required=True)
    p.add_argument("--label_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--teacher_key", default="causal_scores_log1p_sum_norm")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_label_map(label_dir: Path, suites: list[str], teacher_key: str):
    install_numpy_pickle_compat()
    label_map = {}
    expected_total = 0
    for suite in suites:
        with (label_dir / f"gradient_labels_{suite}.pkl").open("rb") as f:
            records = pickle.load(f)
        expected_total += len(records)
        for rec in records:
            key = (str(rec["suite"]), int(rec["episode_index"]), int(rec["step_index"]))
            if key in label_map:
                raise RuntimeError(f"duplicate label key: {key}")
            label_map[key] = torch.tensor(normalized_teacher_scores(rec, key=teacher_key), dtype=torch.float32)
    return label_map, expected_total


def main():
    args = parse_args()
    base = Path(args.base_cache_dir)
    label_dir = Path(args.label_dir)
    out = Path(args.output_dir)
    if out.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out} exists; pass --overwrite")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "shards").mkdir(exist_ok=True)

    base_index_path = base / "index.json"
    if not base_index_path.exists():
        raise FileNotFoundError(base_index_path)
    index = json.loads(base_index_path.read_text(encoding="utf-8"))
    label_map, expected_total = load_label_map(label_dir, args.suites, args.teacher_key)

    matched = 0
    missing = []
    new_index = dict(index)
    new_index["args"] = dict(index.get("args", {}))
    new_index["args"]["label_dir"] = str(label_dir)
    new_index["args"]["teacher_key"] = args.teacher_key
    new_index["source_cache_dir"] = str(base)
    new_index["relabel_only"] = True
    new_index["num_records"] = int(index.get("num_records", 0))

    for info in index["shards"]:
        src = base / "shards" / info["file"]
        dst = out / "shards" / info["file"]
        shard = torch.load(src, map_location="cpu", weights_only=False)
        teachers = []
        for meta in shard["meta"]:
            key = (str(meta["suite"]), int(meta["episode_index"]), int(meta["step_index"]))
            teacher = label_map.get(key)
            if teacher is None:
                missing.append(key)
                teacher = torch.zeros_like(shard["teacher"][0])
            teachers.append(teacher)
            matched += 1
        if missing:
            raise RuntimeError(f"missing label keys, first={missing[:5]}")
        shard["teacher"] = torch.stack(teachers, dim=0)
        torch.save(shard, dst)

    if matched != expected_total or matched != int(index.get("num_records", matched)):
        raise RuntimeError(
            f"relabel count mismatch: matched={matched}, expected_labels={expected_total}, "
            f"base_records={index.get('num_records')}"
        )
    (out / "index.json").write_text(json.dumps(new_index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    validation = {
        "matched": matched,
        "expected_labels": expected_total,
        "source_cache_dir": str(base),
        "label_dir": str(label_dir),
        "teacher_key": args.teacher_key,
    }
    (out / "RELABEL_VALIDATION.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[RELABEL_DONE] {matched} samples -> {out}")


if __name__ == "__main__":
    main()
