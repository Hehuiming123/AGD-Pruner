#!/usr/bin/env python3
"""Materialize nested fixed-subset compact shards for fast Gate training.

The original OpenVLA-OFT feature caches store ~1K samples per shard; each shard
is several GB because token_feat is [B, 512, 4096].  If a fixed 5K/10K subset is
selected uniformly across the full cache, every epoch touches many huge shards
for only a few rows, which makes training I/O-bound.

This utility selects a deterministic nested, approximately uniform subset once
and writes only those rows into compact shards.  Then training can use:

  --sample_strategy prefix --max_records {5K,10K,...}

The prefixes are fixed and nested, so scale ablations differ only in how many
samples from the same ordered compact set are used.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


_INDEX_CACHE: Dict[Path, Dict[str, int]] = {}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--shard_dirs", nargs="+", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_records", type=int, required=True)
    p.add_argument("--milestones", default="", help="Comma list used for metadata, e.g. 5000,10000,20000,30000")
    p.add_argument("--records_per_shard", type=int, default=256)
    p.add_argument("--seed", type=int, default=20260705)
    p.add_argument("--torch_load_mmap", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def shard_files(shard_dirs: Sequence[str]) -> List[Path]:
    per_dir: List[List[Path]] = []
    for d in shard_dirs:
        files = sorted(Path(d).glob("shard_*.pt"))
        if files:
            per_dir.append(files)
    out: List[Path] = []
    max_len = max((len(x) for x in per_dir), default=0)
    for i in range(max_len):
        for files in per_dir:
            if i < len(files):
                out.append(files[i])
    # preserve round-robin order while removing accidental duplicates
    seen = set()
    unique = []
    for p in out:
        s = str(p)
        if s not in seen:
            unique.append(p)
            seen.add(s)
    return unique


def shard_len_from_index(path: Path) -> Optional[int]:
    index_path = path.parent.parent / "index.json"
    if not index_path.exists():
        return None
    index_path = index_path.resolve()
    if index_path not in _INDEX_CACHE:
        obj = json.load(open(index_path, "r", encoding="utf-8"))
        by_file: Dict[str, int] = {}
        for row in obj.get("shards", []):
            name = row.get("file")
            n = row.get("num_samples", row.get("num_records"))
            if name is not None and n is not None:
                by_file[str(name)] = int(n)
        _INDEX_CACHE[index_path] = by_file
    return _INDEX_CACHE[index_path].get(path.name)


def shard_len(path: Path, args: argparse.Namespace) -> int:
    n = shard_len_from_index(path)
    if n is not None:
        return int(n)
    kwargs = {"map_location": "cpu", "weights_only": False}
    if args.torch_load_mmap:
        kwargs["mmap"] = True
    shard = torch.load(path, **kwargs)
    if isinstance(shard, dict) and "records" in shard:
        return int(len(shard["records"]))
    if isinstance(shard, dict) and "teacher" in shard:
        return int(shard["teacher"].shape[0])
    if isinstance(shard, dict) and "token_feat" in shard:
        return int(shard["token_feat"].shape[0])
    raise ValueError(f"Unsupported shard schema for length: {path}")


def enumerate_keys(paths: Sequence[Path], args: argparse.Namespace) -> List[Tuple[str, int]]:
    keys: List[Tuple[str, int]] = []
    for p in paths:
        n = shard_len(p, args)
        keys.extend((str(p), i) for i in range(n))
    return keys


def nested_uniform_order(keys: Sequence[Tuple[str, int]], max_records: int) -> List[Tuple[str, int]]:
    """Build a nested prefix order whose prefixes are approximately uniform."""
    n = len(keys)
    cap = min(int(max_records), n)
    if cap <= 0:
        return []
    # Start from a dense uniform grid for the maximum scale.
    dense = np.linspace(0, n - 1, num=cap, dtype=np.int64).tolist()
    dense = list(dict.fromkeys(int(i) for i in dense))
    if len(dense) < cap:
        used = set(dense)
        for i in range(n):
            if i not in used:
                dense.append(i)
                if len(dense) >= cap:
                    break
    # Reorder the dense grid by recursive midpoint/farthest coverage, so early
    # prefixes are still spread over the whole dataset instead of occupying only
    # the beginning of the max-scale grid.
    ordered_pos: List[int] = []

    def rec(lo: int, hi: int) -> None:
        if lo > hi:
            return
        mid = (lo + hi) // 2
        ordered_pos.append(mid)
        rec(lo, mid - 1)
        rec(mid + 1, hi)

    # Include boundaries first to keep full coverage even for tiny subsets.
    if dense:
        ordered_pos.append(0)
    if len(dense) > 1:
        ordered_pos.append(len(dense) - 1)
    rec(1, len(dense) - 2)
    seen_pos = set()
    out = []
    for pos in ordered_pos:
        if 0 <= pos < len(dense) and pos not in seen_pos:
            out.append(keys[dense[pos]])
            seen_pos.add(pos)
        if len(out) >= cap:
            break
    return out


def load_tensor_shard(path: Path, args: argparse.Namespace) -> Dict:
    kwargs = {"map_location": "cpu", "weights_only": False}
    if args.torch_load_mmap:
        kwargs["mmap"] = True
    shard = torch.load(path, **kwargs)
    if not (isinstance(shard, dict) and "token_feat" in shard and "teacher" in shard):
        raise ValueError(f"Only tensorized OpenVLA-OFT shards are supported here: {path}")
    return shard


def append_rows(buffers: Dict[str, List], shard: Dict, idxs: Sequence[int], src_path: str) -> None:
    idx_t = torch.as_tensor(list(idxs), dtype=torch.long)
    for key in ("token_feat", "pos", "cam_id", "instr_embed", "state", "teacher", "subset_teacher"):
        if key in shard:
            buffers.setdefault(key, []).append(shard[key].index_select(0, idx_t).detach().cpu().clone())
    metas = shard.get("meta", [{} for _ in range(int(shard["teacher"].shape[0]))])
    out_meta = []
    for i in idxs:
        m = dict(metas[int(i)]) if isinstance(metas, list) else {}
        m["_source_shard"] = src_path
        m["_source_index"] = int(i)
        out_meta.append(m)
    buffers.setdefault("meta", []).extend(out_meta)


def flush(buffers: Dict[str, List], out_dir: Path, shard_id: int, index_rows: List[Dict]) -> int:
    n = len(buffers.get("meta", []))
    if n <= 0:
        return shard_id
    out = {}
    for key, chunks in list(buffers.items()):
        if key == "meta":
            out[key] = chunks
        else:
            out[key] = torch.cat(chunks, dim=0)
    out_path = out_dir / "shards" / f"shard_{shard_id:05d}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_path)
    index_rows.append({"file": out_path.name, "num_samples": n})
    buffers.clear()
    return shard_id + 1


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite non-empty output_dir: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "shards").mkdir(parents=True, exist_ok=True)
    paths = shard_files(args.shard_dirs)
    t0 = time.perf_counter()
    keys = enumerate_keys(paths, args)
    selected = nested_uniform_order(keys, args.max_records)
    by_path: Dict[str, List[int]] = {}
    for path_s, idx in selected:
        by_path.setdefault(path_s, []).append(int(idx))
    plan = {
        "max_records": int(args.max_records),
        "milestones": [int(x) for x in args.milestones.split(",") if x.strip()],
        "records_per_shard": int(args.records_per_shard),
        "num_source_shards": len(paths),
        "num_source_records": len(keys),
        "num_selected_records": len(selected),
        "sample_order": "nested_uniform_prefix",
        "created_unix": time.time(),
        "source_dirs": [str(x) for x in args.shard_dirs],
    }
    write_json(out_dir / "plan.json", plan)
    print("[plan] " + json.dumps(plan, ensure_ascii=False), flush=True)

    index_rows: List[Dict] = []
    buffers: Dict[str, List] = {}
    shard_id = 0
    selected_written = 0
    for path_s, idxs in by_path.items():
        idxs = sorted(idxs)
        shard = load_tensor_shard(Path(path_s), args)
        for start in range(0, len(idxs), args.records_per_shard):
            part = idxs[start : start + args.records_per_shard]
            append_rows(buffers, shard, part, path_s)
            selected_written += len(part)
            if len(buffers.get("meta", [])) >= args.records_per_shard:
                shard_id = flush(buffers, out_dir, shard_id, index_rows)
        print(f"[copy] {selected_written}/{len(selected)} from {path_s}", flush=True)
    shard_id = flush(buffers, out_dir, shard_id, index_rows)
    index = {
        "num_records": int(selected_written),
        "num_shards": len(index_rows),
        "shards": index_rows,
        "plan": plan,
        "elapsed_s": time.perf_counter() - t0,
    }
    write_json(out_dir / "index.json", index)
    print("[done] " + json.dumps(index, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
