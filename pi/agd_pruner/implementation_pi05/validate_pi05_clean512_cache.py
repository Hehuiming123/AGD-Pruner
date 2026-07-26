#!/usr/bin/env python3
"""Validate clean PI0.5 512-token label/cache outputs."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_records", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    cache_index = out / "feature_cache" / "index.json"
    if not cache_index.exists():
        raise FileNotFoundError(f"{cache_index} missing; run --mode finalize first")

    index = json.loads(cache_index.read_text(encoding="utf-8"))
    label_maps: dict[str, dict[int, np.ndarray]] = {}
    for version in ("v1", "v2", "v3mix"):
        path = out / f"labels_{version}" / "gradient_labels_all.pkl"
        rows = pickle.load(path.open("rb"))
        label_maps[version] = {
            int(row["dataset_index"]): np.asarray(row["causal_scores_raw"], dtype=np.float32)
            for row in rows
        }

    checked = 0
    bad: list[str] = []
    for shard in index["shards"]:
        records = torch.load(out / "feature_cache" / "shards" / shard["file"], map_location="cpu", weights_only=False)[
            "records"
        ]
        for rec in records:
            dataset_index = int(rec["meta"]["dataset_index"])
            valid = torch.as_tensor(rec["valid_token_mask"], dtype=torch.bool)
            fields = {
                "token_feat": rec["token_feat"].shape[0],
                "pos": rec["pos"].shape[0],
                "cam_id": rec["cam_id"].shape[0],
                "valid": valid.shape[0],
            }
            if set(fields.values()) != {512}:
                bad.append(f"{dataset_index}: cache lengths {fields}")
            if int(valid.sum()) != 512:
                bad.append(f"{dataset_index}: valid sum {int(valid.sum())}/512")
            if tuple(rec["meta"].get("view_lengths", ())) != (256, 256):
                bad.append(f"{dataset_index}: view_lengths={rec['meta'].get('view_lengths')}")
            if tuple(rec["meta"].get("view_valid", ())) != (True, True):
                bad.append(f"{dataset_index}: view_valid={rec['meta'].get('view_valid')}")
            for version, label_map in label_maps.items():
                scores = label_map.get(dataset_index)
                if scores is None:
                    bad.append(f"{dataset_index}: missing {version} label")
                    continue
                if scores.shape != (512,):
                    bad.append(f"{dataset_index}: {version} shape={scores.shape}")
                if not np.isfinite(scores).all():
                    bad.append(f"{dataset_index}: {version} non-finite scores")
            checked += 1
            if args.max_records and checked >= int(args.max_records):
                break
        if args.max_records and checked >= int(args.max_records):
            break

    summary = {
        "output_dir": str(out),
        "checked_records": checked,
        "num_shards": int(index.get("num_shards", len(index["shards"]))),
        "pass": not bad,
        "errors": bad[:20],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
