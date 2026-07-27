#!/usr/bin/env python3
"""Augment causal Gate feature cache with redundancy-aware subset targets.

This script does not regenerate gradient labels and does not run the VLA model.
It reads the existing feature cache:

    token_feat, pos, cam_id, instr_embed, state, teacher

and appends:

    subset_teacher: [B, R, N]

where each binary mask is a same-budget MMR subset target for one keep ratio.

The goal is Action-Causal Set Distillation:

* `teacher` keeps the original gradient-sensitivity score for full ranking;
* `subset_teacher` teaches the Gate which non-redundant evidence set should be
  kept under fixed token budgets.

中文说明：
这个脚本只是在已有缓存上补充“集合蒸馏标签”，不会重新计算梯度，也不会重新生成 RLDS 标签。
MMR 只在离线阶段执行一次；推理阶段仍然只有 Gate 一次前向 + top-k。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.complementary_selector import redundancy_select_indices
from causal_pruning.common.masks import topk_mask


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--keep_ratios", type=str, default="0.7,0.5,0.3,0.1")
    p.add_argument("--lambda_redundancy", type=float, default=0.05)
    p.add_argument("--candidate_ratio", type=float, default=2.0)
    p.add_argument("--redundancy_mode", choices=["greedy", "density", "spatial_nms"], default="greedy")
    p.add_argument("--density_top_r", type=int, default=8)
    p.add_argument("--spatial_sigma", type=float, default=0.10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max_shards", type=int, default=-1)
    p.add_argument("--max_samples_per_shard", type=int, default=-1)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def parse_float_list(text: str) -> list[float]:
    return [float(x) for x in text.replace(",", " ").split() if x.strip()]


def normalize01(x: torch.Tensor) -> torch.Tensor:
    x = torch.nan_to_num(x.float().reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    lo = x.min()
    hi = x.max()
    if torch.isclose(lo, hi):
        return torch.zeros_like(x)
    return (x - lo) / (hi - lo).clamp_min(1e-8)


def select_mmr_mask(
    token_feat: torch.Tensor,
    pos: torch.Tensor,
    scores: torch.Tensor,
    cam_ids: torch.Tensor,
    keep_ratio: float,
    args,
) -> torch.Tensor:
    """Return a same per-camera-budget MMR target mask."""
    n = int(scores.numel())
    out = torch.zeros(n, dtype=torch.bool, device=scores.device)
    # 这里使用原始 V1-new Gate 相同的 per-camera 固定预算来生成 subset teacher。
    # 这样 subset_bce 学到的是“同样预算下更非冗余的 token 集合”，不会混入视角预算变量。
    causal_np = topk_mask(
        scores.detach().cpu().numpy(),
        float(keep_ratio),
        cam_ids=cam_ids.detach().cpu().numpy(),
        per_camera=True,
    )
    for cam in torch.unique(cam_ids.long()).tolist():
        idx = torch.nonzero(cam_ids == int(cam), as_tuple=True)[0]
        k = int(causal_np[idx.detach().cpu().numpy()].sum())
        if k <= 0:
            continue
        local_sel = redundancy_select_indices(
            token_feat[idx],
            scores[idx],
            k,
            positions=pos[idx],
            mode=args.redundancy_mode,
            lambda_redundancy=args.lambda_redundancy,
            candidate_ratio=args.candidate_ratio,
            density_top_r=args.density_top_r,
            spatial_sigma=args.spatial_sigma,
        )
        out[idx[local_sel]] = True
    return out


def build_subset_targets_for_shard(shard: dict, keep_ratios: list[float], args, device: torch.device):
    token_feat = shard["token_feat"]
    pos = shard["pos"]
    cam_id = shard["cam_id"]
    teacher = shard["teacher"]
    n_samples = int(teacher.shape[0])
    if args.max_samples_per_shard > 0:
        n_samples = min(n_samples, int(args.max_samples_per_shard))
    out = torch.zeros((teacher.shape[0], len(keep_ratios), teacher.shape[1]), dtype=torch.float16)
    stats = []
    for i in range(n_samples):
        feat_i = token_feat[i].to(device=device, dtype=torch.float32, non_blocking=True)
        pos_i = pos[i].to(device=device, dtype=torch.float32, non_blocking=True)
        cam_i = cam_id[i].to(device=device, dtype=torch.long, non_blocking=True)
        score_i = normalize01(teacher[i].to(device=device, dtype=torch.float32, non_blocking=True))
        masks = []
        for keep in keep_ratios:
            mask = select_mmr_mask(feat_i, pos_i, score_i, cam_i, keep, args)
            masks.append(mask.float().cpu())
        masks_t = torch.stack(masks, dim=0).to(dtype=torch.float16)
        out[i] = masks_t
        stats.append([float(m.mean().item()) for m in masks_t])
        if args.dry_run and i >= 1:
            break
    if args.dry_run and n_samples < teacher.shape[0]:
        # Leave unprocessed rows as zeros in dry-run; this path is only for syntax/shape checks.
        pass
    return out, np.asarray(stats, dtype=np.float32)


def main():
    args = parse_args()
    cache_dir = Path(args.cache_dir)
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_dir} exists. Pass --overwrite to replace it.")
        shutil.rmtree(output_dir)
    (output_dir / "shards").mkdir(parents=True, exist_ok=True)

    keep_ratios = parse_float_list(args.keep_ratios)
    index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    shards = index["shards"]
    if args.max_shards > 0:
        shards = shards[: args.max_shards]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    out_index = dict(index)
    out_index["source_cache_dir"] = str(cache_dir)
    out_index["action_causal_set_distill"] = {
        "subset_teacher_key": "subset_teacher",
        "keep_ratios": keep_ratios,
        "lambda_redundancy": float(args.lambda_redundancy),
        "candidate_ratio": float(args.candidate_ratio),
        "redundancy_mode": str(args.redundancy_mode),
        "density_top_r": int(args.density_top_r),
        "spatial_sigma": float(args.spatial_sigma),
        "created_at_unix": time.time(),
        "note": "MMR subset targets are generated from existing gradient-sensitivity teacher and cached token features.",
    }
    out_index["shards"] = []

    all_stats = []
    for si, info in enumerate(shards):
        src = cache_dir / "shards" / info["file"]
        print(f"[subset] shard {si+1}/{len(shards)} {src}", flush=True)
        shard = torch.load(src, map_location="cpu", weights_only=False)
        orig_n = int(shard["teacher"].shape[0])
        subset_teacher, stats = build_subset_targets_for_shard(shard, keep_ratios, args, device)
        if args.dry_run:
            keep_n = min(orig_n, max(2, int(args.max_samples_per_shard) if args.max_samples_per_shard > 0 else 2))
            for key, val in list(shard.items()):
                if isinstance(val, torch.Tensor) and val.shape[:1] == (orig_n,):
                    shard[key] = val[:keep_n].contiguous()
                elif key == "meta" and isinstance(val, list):
                    shard[key] = val[:keep_n]
            subset_teacher = subset_teacher[:keep_n].contiguous()
        shard["subset_teacher"] = subset_teacher
        shard.setdefault("subset_keep_ratios", torch.tensor(keep_ratios, dtype=torch.float32))
        out_file = info["file"]
        torch.save(shard, output_dir / "shards" / out_file)
        out_info = dict(info)
        out_info["file"] = out_file
        out_info["has_subset_teacher"] = True
        out_info["subset_keep_ratios"] = keep_ratios
        if args.dry_run:
            out_info["num_samples"] = int(shard["teacher"].shape[0])
        out_index["shards"].append(out_info)
        if stats.size:
            all_stats.append(stats)
        if args.dry_run:
            print("[dry-run] stopping after one shard", flush=True)
            break

    if all_stats:
        stacked = np.concatenate(all_stats, axis=0)
        out_index["subset_target_mean_keep"] = {
            f"{keep:.2f}": float(stacked[:, i].mean()) for i, keep in enumerate(keep_ratios)
        }
    if args.dry_run:
        out_index["num_records"] = int(sum(s.get("num_samples", 0) for s in out_index["shards"]))
    (output_dir / "index.json").write_text(json.dumps(out_index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] wrote augmented cache: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
