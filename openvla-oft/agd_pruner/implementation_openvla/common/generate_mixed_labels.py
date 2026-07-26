#!/usr/bin/env python3
"""Generate V3 mixed self-action + expert-residual gradient labels."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.generate_labels import encode_image_jpg, write_json, write_pickle
from causal_pruning.common.mixed_label_utils import mixed_scores, rank_corr, topk_overlap
from causal_pruning.common.openvla_pruning_model import checkpoint_for_suite, OpenVLAPruningModel
from causal_pruning.common.rlds_utils import (
    expert_action_chunk,
    extract_step_payload,
    image_sha1,
    iter_rlds_episodes,
    normalize_scores,
    sample_indices,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--calibration_json", required=True)
    p.add_argument("--samples_per_episode", type=int, default=20)
    p.add_argument("--max_states_per_suite", type=int, default=None)
    p.add_argument("--skip_first_steps", type=int, default=0)
    p.add_argument("--skip_last_steps", type=int, default=0)
    p.add_argument("--expert_norm_mode", choices=["q99", "bounds"], default="q99")
    p.add_argument("--lambda_max", type=float, default=0.3)
    p.add_argument("--mid_weight", type=float, default=0.2)
    p.add_argument("--outlier_weight", type=float, default=0.05)
    p.add_argument("--use_global_quantiles", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--no_attention", action="store_true")
    p.add_argument("--image_storage", choices=["none", "jpg"], default="jpg")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--strict_no_missing",
        action="store_true",
        help="Abort on any failed sample instead of silently skipping it.",
    )
    return p.parse_args()


def calibration_for_suite(calib: dict, suite: str, use_global: bool) -> tuple[float, float]:
    if use_global:
        q = calib["global_residual_error_quantiles"]
    else:
        q = calib["suite_summaries"][suite]["residual_error_quantiles"]
    return float(q["q50"]), float(q["q90"])


def build_mixed_record(
    args,
    suite,
    dataset_name,
    ds_path,
    episode_index,
    step_index,
    steps,
    payload,
    grad_self,
    grad_res,
    mixed,
    mix_info,
    sample_rank,
    expert,
    checkpoint_path,
    q50,
    q90,
):
    norms = normalize_scores(mixed)
    images = payload["images"]
    rec = {
        "schema_version": "openvla_oft_gradient_causal_v4_mixed_self_residual",
        "label_type": "mixed_self_action_and_expert_residual_gradient",
        "source_type": "rlds_demo_episode",
        "success_assumption": "expert_demo_success",
        "suite": suite,
        "source_suite": suite,
        "dataset_name": dataset_name,
        "rlds_path": ds_path,
        "episode_index": int(episode_index),
        "episode_id": int(episode_index),
        "step_index": int(step_index),
        "episode_num_steps": int(len(steps)),
        "sample_rank_in_episode": int(sample_rank),
        "samples_per_episode": int(args.samples_per_episode),
        "task_id": int(episode_index % 10),
        "language_instruction": payload["instruction"],
        "instruction": payload["instruction"],
        "state": payload["state"].astype(np.float32),
        "image_names": ["agentview", "wrist"],
        "image_shapes": [list(x.shape) for x in images],
        "image_sha1": [image_sha1(x) for x in images],
        "image_storage": args.image_storage,
        "images": [encode_image_jpg(x) for x in images] if args.image_storage == "jpg" else None,
        "num_vis_tokens": int(grad_self["num_vis_tokens"]),
        # Training-compatible fields.  Downstream code can keep using the same
        # causal_scores_log1p_sum_norm key.
        "causal_scores": norms["raw"],
        "causal_scores_raw": norms["raw"],
        "causal_scores_sum_norm": norms["sum_norm"],
        "causal_scores_max_norm": norms["max_norm"],
        "causal_scores_log1p_sum_norm": norms["log1p_sum_norm"],
        "full_action": grad_self["normalized_action"],
        "teacher_action": grad_self["normalized_action"],
        "objective": "mixed_self_l2_sum_plus_weighted_expert_residual_l2_sum",
        "objective_value": float((1.0 - mix_info["lambda_t"]) * grad_self["objective_value"] + mix_info["lambda_t"] * grad_res["objective_value"]),
        "label_version": "v3_mixed_self_residual",
        "gradient_target": "projected_vision_embeddings",
        "hidden_alignment": "openvla_language_model_prenorm_hidden",
        "checkpoint_path": checkpoint_path,
        "created_at_unix": time.time(),
        # Diagnostics for ablation and later analysis.
        "causal_scores_self_raw": np.asarray(grad_self["causal_scores"], dtype=np.float32),
        "causal_scores_residual_raw": np.asarray(grad_res["causal_scores"], dtype=np.float32),
        "self_objective_value": float(grad_self["objective_value"]),
        "residual_objective_value": float(grad_res["objective_value"]),
        "residual_error": float(grad_res["objective_value"]),
        "mixed_label_info": {
            **mix_info,
            "suite_q50": float(q50),
            "suite_q90": float(q90),
            "self_res_rank_corr": rank_corr(grad_self["causal_scores"], grad_res["causal_scores"]),
            "self_res_overlap_keep_0.3": topk_overlap(grad_self["causal_scores"], grad_res["causal_scores"], 0.3),
            "self_res_overlap_keep_0.1": topk_overlap(grad_self["causal_scores"], grad_res["causal_scores"], 0.1),
        },
        "expert_action_raw": expert["expert_action_raw"],
        "expert_action_norm": expert["expert_action_norm"],
        "expert_action_valid_mask": expert["expert_action_valid_mask"],
        "residual_action_norm": grad_self["normalized_action"] - expert["expert_action_norm"],
        # Attention baselines come from self forward unless disabled.
        "action_attention_scores": grad_self["action_attention_scores"],
        "text_attention_scores": grad_self["text_attention_scores"],
        "vl_semantic_attention_scores": grad_self["vl_semantic_attention_scores"],
    }
    return rec


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = json.loads(Path(args.calibration_json).read_text())

    for suite in args.suites:
        checkpoint_path = checkpoint_for_suite(suite, args.pretrained_checkpoint)
        label_path = out_dir / f"gradient_labels_{suite}.pkl"
        summary_path = out_dir / f"gradient_labels_{suite}_summary.json"
        if label_path.exists() and not args.overwrite:
            raise FileExistsError(f"{label_path} exists; pass --overwrite")
        q50, q90 = calibration_for_suite(calib, suite, args.use_global_quantiles)
        model = OpenVLAPruningModel(
            pretrained_checkpoint=checkpoint_path,
            suite=suite,
            device=args.device,
            dtype=args.dtype,
            num_images_in_input=2,
            use_proprio=True,
        )
        action_stats = model.vla.norm_stats[model.cfg.unnorm_key]["action"]
        dataset_name, ds_path, ds = iter_rlds_episodes(args.data_dir, suite)
        records, failures, candidates = [], 0, 0
        lambda_vals = []
        for ep_idx, episode in tqdm(enumerate(ds), desc=f"{suite} v3_mixed", dynamic_ncols=True):
            steps = list(episode["steps"])
            for sample_rank, step_idx in enumerate(
                sample_indices(len(steps), args.samples_per_episode, args.skip_first_steps, args.skip_last_steps)
            ):
                if args.max_states_per_suite is not None and len(records) >= args.max_states_per_suite:
                    break
                candidates += 1
                payload = extract_step_payload(steps[int(step_idx)])
                if payload is None:
                    failures += 1
                    if args.strict_no_missing:
                        raise RuntimeError(
                            f"Missing RLDS payload for {suite} ep={ep_idx} step={int(step_idx)}"
                        )
                    continue
                expert = expert_action_chunk(steps, int(step_idx), model.chunk_len, action_stats, args.expert_norm_mode)
                try:
                    grad_self = model.gradient_scores(
                        payload["images"],
                        payload["instruction"],
                        payload["state"],
                        objective="self_l2_sum",
                        compute_attention=not args.no_attention,
                    )
                    grad_res = model.gradient_scores(
                        payload["images"],
                        payload["instruction"],
                        payload["state"],
                        objective="expert_residual_l2_sum",
                        expert_action_norm=expert["expert_action_norm"],
                        expert_valid_mask=expert["expert_action_valid_mask"],
                        compute_attention=False,
                    )
                    mixed, mix_info = mixed_scores(
                        grad_self["causal_scores"],
                        grad_res["causal_scores"],
                        float(grad_res["objective_value"]),
                        q50,
                        q90,
                        lambda_max=float(args.lambda_max),
                        mid_weight=float(args.mid_weight),
                        outlier_weight=float(args.outlier_weight),
                    )
                    lambda_vals.append(float(mix_info["lambda_t"]))
                    records.append(
                        build_mixed_record(
                            args,
                            suite,
                            dataset_name,
                            ds_path,
                            ep_idx,
                            int(step_idx),
                            steps,
                            payload,
                            grad_self,
                            grad_res,
                            mixed,
                            mix_info,
                            sample_rank,
                            expert,
                            checkpoint_path,
                            q50,
                            q90,
                        )
                    )
                except Exception as exc:
                    failures += 1
                    if args.strict_no_missing:
                        raise RuntimeError(
                            f"Strict label generation failed for {suite} ep={ep_idx} step={int(step_idx)}"
                        ) from exc
                    print(f"[WARN] mixed {suite} ep={ep_idx} step={int(step_idx)} failed: {exc}", flush=True)
                model.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if args.max_states_per_suite is not None and len(records) >= args.max_states_per_suite:
                break
        write_pickle(label_path, records)
        summary = {
            "schema_version": "openvla_oft_gradient_causal_v3_mixed_self_residual",
            "suite": suite,
            "num_labels": len(records),
            "num_failures": failures,
            "num_candidates": candidates,
            "objective": "mixed_self_l2_sum_plus_weighted_expert_residual_l2_sum",
            "pretrained_checkpoint": checkpoint_path,
            "calibration_json": str(args.calibration_json),
            "q50": float(q50),
            "q90": float(q90),
            "lambda_max": float(args.lambda_max),
            "lambda_t_mean": float(np.mean(lambda_vals)) if lambda_vals else 0.0,
            "lambda_t_min": float(np.min(lambda_vals)) if lambda_vals else 0.0,
            "lambda_t_max": float(np.max(lambda_vals)) if lambda_vals else 0.0,
        }
        if args.strict_no_missing and failures != 0:
            raise RuntimeError(f"{suite} strict_no_missing expected 0 failures, got {failures}")
        write_json(summary_path, summary)
        print(f"[MIXED_DONE] {suite}: {len(records)} labels -> {label_path}")


if __name__ == "__main__":
    main()
