#!/usr/bin/env python3
"""Refuse PI0.5 training when labels and feature-cache records do not match."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--label_dir", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def load_labels(path: Path) -> dict[int, dict]:
    with (path / "gradient_labels_all.pkl").open("rb") as handle:
        rows = pickle.load(handle)
    result = {int(row["dataset_index"]): row for row in rows}
    if len(result) != len(rows):
        raise RuntimeError(f"duplicate dataset_index values in {path}")
    return result


def main() -> None:
    args = parse_args()
    cache_dir, label_dir = Path(args.cache_dir), Path(args.label_dir)
    labels = load_labels(label_dir)
    index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    checked = 0
    seen: set[int] = set()
    for shard_info in index["shards"]:
        payload = torch.load(cache_dir / "shards" / shard_info["file"], map_location="cpu", weights_only=False)
        for record in payload["records"]:
            meta = record["meta"]
            dataset_index = int(meta["dataset_index"])
            if dataset_index in seen:
                raise RuntimeError(f"duplicate cache dataset_index {dataset_index}")
            seen.add(dataset_index)
            label = labels.get(dataset_index)
            if label is None:
                raise RuntimeError(f"cache record {dataset_index} has no label")
            for key in ("suite", "episode_index", "step_index", "sample_rank_in_episode", "instruction", "image_sha1"):
                if meta.get(key) != label.get(key):
                    raise RuntimeError(f"{dataset_index}: {key} mismatch")
            label_state = np.asarray(label["state"], dtype=np.float32)
            cache_state = np.asarray(record["state"], dtype=np.float32)
            if label_state.shape != cache_state.shape or not np.allclose(label_state, cache_state, atol=1e-6, rtol=0.0):
                raise RuntimeError(f"{dataset_index}: transformed state mismatch")
            valid = np.asarray(record["valid_token_mask"], dtype=bool)
            if valid.size != int(label["num_vis_tokens"]) or int(valid.sum()) != int(label["num_valid_visual_tokens"]):
                raise RuntimeError(f"{dataset_index}: visual-token validity mismatch")
            checked += 1
    if seen != set(labels):
        missing = len(set(labels) - seen)
        extra = len(seen - set(labels))
        raise RuntimeError(f"label/cache index sets differ: missing_cache={missing}, extra_cache={extra}")
    report = {
        "schema_version": "pi05_label_cache_alignment_v1",
        "status": "passed",
        "cache_dir": str(cache_dir),
        "label_dir": str(label_dir),
        "checked_records": checked,
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
