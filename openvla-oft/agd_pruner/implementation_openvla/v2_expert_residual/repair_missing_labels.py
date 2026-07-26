#!/usr/bin/env python3
"""Repair missing V2 expert-residual labels without regenerating a full suite."""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.generate_labels import build_record, write_json, write_pickle
from causal_pruning.common.openvla_pruning_model import OpenVLAPruningModel, checkpoint_for_suite
from causal_pruning.common.rlds_utils import (
    expert_action_chunk,
    extract_step_payload,
    iter_rlds_episodes,
    sample_indices,
)


EXPECTED_LABELS = {
    "libero_spatial": 8640,
    "libero_object": 9080,
    "libero_goal": 8560,
    "libero_10": 7580,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", required=True)
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--samples_per_episode", type=int, default=20)
    p.add_argument("--skip_first_steps", type=int, default=0)
    p.add_argument("--skip_last_steps", type=int, default=0)
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--expert_norm_mode", choices=["q99", "bounds"], default="q99")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--image_storage", choices=["none", "jpg"], default="jpg")
    p.add_argument("--objective", default="expert_residual_l2_sum")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def backup(path: Path) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = path.with_name(f"{path.name}.bak.{stamp}")
    out.write_bytes(path.read_bytes())
    return out


def main():
    args = parse_args()
    label_dir = Path(args.label_dir)
    label_path = label_dir / f"gradient_labels_{args.suite}.pkl"
    summary_path = label_dir / f"gradient_labels_{args.suite}_summary.json"
    if not label_path.exists():
        raise FileNotFoundError(label_path)
    records = load_pickle(label_path)
    existing = {(int(r["episode_index"]), int(r["step_index"])) for r in records}

    dataset_name, ds_path, ds = iter_rlds_episodes(args.data_dir, args.suite)
    targets = []
    for ep_idx, episode in enumerate(ds):
        steps = list(episode["steps"])
        picks = sample_indices(
            len(steps),
            args.samples_per_episode,
            args.skip_first_steps,
            args.skip_last_steps,
        )
        for sample_rank, step_idx in enumerate(picks):
            key = (int(ep_idx), int(step_idx))
            if key not in existing:
                targets.append((int(ep_idx), int(step_idx), int(sample_rank), steps))

    expected = EXPECTED_LABELS.get(args.suite)
    print(f"[REPAIR] suite={args.suite} current={len(records)} expected={expected} missing={len(targets)}")
    for ep_idx, step_idx, sample_rank, _ in targets:
        print(f"[REPAIR] missing ep={ep_idx} step={step_idx} sample_rank={sample_rank}")

    if not targets:
        print("[REPAIR] nothing to repair")
        return
    if args.dry_run:
        return

    checkpoint_path = checkpoint_for_suite(args.suite, args.pretrained_checkpoint)
    model = OpenVLAPruningModel(
        pretrained_checkpoint=checkpoint_path,
        suite=args.suite,
        device=args.device,
        dtype=args.dtype,
        num_images_in_input=2,
        use_proprio=True,
    )
    action_stats = model.vla.norm_stats[model.cfg.unnorm_key]["action"]
    record_args = SimpleNamespace(
        version="v2_expert_residual",
        samples_per_episode=args.samples_per_episode,
        image_storage=args.image_storage,
        objective=args.objective,
    )

    repaired = []
    for ep_idx, step_idx, sample_rank, steps in targets:
        payload = extract_step_payload(steps[step_idx])
        if payload is None:
            raise RuntimeError(f"Cannot decode payload for {args.suite} ep={ep_idx} step={step_idx}")
        expert = expert_action_chunk(steps, step_idx, model.chunk_len, action_stats, args.expert_norm_mode)
        try:
            grad = model.gradient_scores(
                payload["images"],
                payload["instruction"],
                payload["state"],
                objective=args.objective,
                expert_action_norm=expert["expert_action_norm"],
                expert_valid_mask=expert["expert_action_valid_mask"],
                compute_attention=False,
            )
            rec = build_record(
                record_args,
                args.suite,
                dataset_name,
                ds_path,
                ep_idx,
                step_idx,
                steps,
                payload,
                grad,
                sample_rank,
                expert,
                checkpoint_path,
            )
            repaired.append(rec)
            print(f"[REPAIR] done ep={ep_idx} step={step_idx}")
        finally:
            model.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    merged = records + repaired
    merged.sort(key=lambda r: (int(r["episode_index"]), int(r["step_index"]), int(r["sample_rank_in_episode"])))
    if expected is not None and len(merged) != expected:
        raise RuntimeError(f"Repair produced {len(merged)} labels, expected {expected}")
    merged_keys = [(int(r["episode_index"]), int(r["step_index"])) for r in merged]
    if len(set(merged_keys)) != len(merged_keys):
        raise RuntimeError("Repair produced duplicate episode/step keys")

    label_backup = backup(label_path)
    summary_backup = backup(summary_path) if summary_path.exists() else None
    write_pickle(label_path, merged)

    old_summary = {}
    if summary_backup is not None:
        old_summary = json.loads(summary_backup.read_text())
    summary = copy.deepcopy(old_summary)
    summary.update(
        {
            "schema_version": "openvla_oft_gradient_causal_v2_expert_residual_repaired",
            "suite": args.suite,
            "num_labels": len(merged),
            "num_failures": 0,
            "num_candidates": expected or len(merged),
            "objective": args.objective,
            "pretrained_checkpoint": checkpoint_path,
            "repaired_from_num_labels": len(records),
            "repaired_missing_count": len(repaired),
            "repaired_missing_keys": [
                {"episode_index": ep, "step_index": st, "sample_rank_in_episode": sr}
                for ep, st, sr, _ in targets
            ],
            "backup_label_path": str(label_backup),
            "backup_summary_path": str(summary_backup) if summary_backup is not None else None,
            "repaired_at_unix": time.time(),
        }
    )
    write_json(summary_path, summary)
    print(f"[REPAIR] wrote {len(merged)} labels -> {label_path}")


if __name__ == "__main__":
    main()
