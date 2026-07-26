#!/usr/bin/env python3
"""Merge per-suite PI0.5 feature caches into one training cache."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{out} exists and is non-empty; pass --overwrite")
    if out.exists() and args.overwrite:
        shutil.rmtree(out)
    (out / "shards").mkdir(parents=True, exist_ok=True)

    shard_infos = []
    sources = []
    total = 0
    for src_i, src_s in enumerate(args.inputs):
        src = Path(src_s)
        idx = json.loads((src / "index.json").read_text(encoding="utf-8"))
        sources.append({"path": str(src), "index": idx})
        for info in idx["shards"]:
            old = src / "shards" / info["file"]
            new_name = f"src{src_i:02d}_{info['file']}"
            shutil.copy2(old, out / "shards" / new_name)
            n = int(info.get("num_records", info.get("num_samples", 0)))
            shard_infos.append({
                "file": new_name,
                "num_records": n,
                "num_samples": n,
                "source": str(src),
                "source_file": info["file"],
            })
            total += n

    index = {
        "schema_version": "pi05_merged_feature_cache_v1",
        "num_records": int(total),
        "num_samples": int(total),
        "shards": shard_infos,
        "sources": sources,
        "created_at_unix": time.time(),
    }
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[MERGE_CACHE_DONE] {total} -> {out}", flush=True)


if __name__ == "__main__":
    main()
