#!/usr/bin/env python3
"""Generate OpenVLA-OFT stage-aware V1/V2/V3 labels and Gate caches together.

This script keeps the existing OpenVLA-OFT label definitions:

* V1: self-action gradient, objective ``self_l2_sum``.
* V2: expert-residual gradient, objective ``expert_residual_l2_sum``.
* V3: rank-normalized 0.5/0.5 blend of V1 and V2.

Only the sampling policy changes from uniform-20 to stage-aware
25/25/30/50 frames per episode. Feature cache extraction is fused into label
generation so Gate/RiskHead training can start immediately after this script.
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.build_causal_set_distill_targets import select_mmr_mask
from causal_pruning.common.gate import make_gate_metadata, normalized_teacher_scores
from causal_pruning.common.mixed_label_utils import rank_corr, topk_overlap
from causal_pruning.common.openvla_pruning_model import ACTION_DIM, NUM_ACTIONS_CHUNK
from causal_pruning.common.openvla_pruning_model import OpenVLAPruningModel, checkpoint_for_suite
from causal_pruning.common.rlds_utils import (
    expert_action_chunk,
    extract_step_payload,
    image_sha1,
    iter_rlds_episodes,
    normalize_scores,
    tensor_to_numpy,
)
from causal_pruning.common.stageaware_sampling import sample_stageaware_frames, target_count


SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--suites", nargs="+", default=SUITES)
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--cache_output_root", required=True)
    p.add_argument("--skip_first_steps", type=int, default=0)
    p.add_argument("--skip_last_steps", type=int, default=0)
    p.add_argument("--start_episode_index", type=int, default=0, help="Skip episodes before this index; used for chunked generation.")
    p.add_argument("--max_episodes_per_suite", type=int, default=None, help="Process at most this many episodes per suite.")
    p.add_argument("--max_states_per_suite", type=int, default=None)
    p.add_argument(
        "--target_states_per_suite",
        type=int,
        default=None,
        help=(
            "Scale-aware ablation target. If set, distribute approximately this many "
            "stage-aware samples across all episodes of the suite instead of using "
            "the full 25/25/30/50 samples per episode."
        ),
    )
    p.add_argument(
        "--episode_count_for_scaling",
        type=int,
        default=None,
        help="Number of episodes used to distribute --target_states_per_suite.",
    )
    p.add_argument("--expert_norm_mode", choices=["q99", "bounds"], default="q99")
    # Kept for CLI compatibility with older adaptive-mix scripts.  The current
    # V3Mix definition is fixed 0.5 * ranknorm(V1) + 0.5 * ranknorm(V2).
    p.add_argument("--lambda_max", type=float, default=0.3)
    p.add_argument("--mid_weight", type=float, default=0.2)
    p.add_argument("--outlier_weight", type=float, default=0.05)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--no_attention", action="store_true")
    p.add_argument("--image_storage", choices=["none", "jpg"], default="none")
    p.add_argument("--cache_shard_size", type=int, default=512)
    p.add_argument("--cache_dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    p.add_argument(
        "--cache_versions",
        default="v1,v2,v3mix",
        help="Comma/space separated feature caches to write. Labels are always written for v1/v2/v3mix.",
    )
    p.add_argument("--subset_keep_ratios", default="0.9,0.7,0.5,0.3,0.1")
    p.add_argument("--subset_lambda_redundancy", type=float, default=0.05)
    p.add_argument("--subset_candidate_ratio", type=float, default=2.0)
    p.add_argument("--subset_redundancy_mode", choices=["greedy", "density", "spatial_nms"], default="greedy")
    p.add_argument("--subset_density_top_r", type=int, default=8)
    p.add_argument("--subset_spatial_sigma", type=float, default=0.10)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def parse_float_list(text: str) -> List[float]:
    return [float(x) for x in text.replace(",", " ").split() if x.strip()]


def write_pickle(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def cache_torch_dtype(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def rank_norm_scores(scores: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if values.size <= 1:
        return np.zeros_like(values, dtype=np.float32)
    order = np.argsort(np.argsort(values, kind="stable")).astype(np.float32)
    denom = float(max(values.size - 1, 1))
    return (order / denom).astype(np.float32)


def encode_image_jpg(image: np.ndarray) -> bytes:
    import cv2

    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("Failed to JPEG encode image")
    return encoded.tobytes()


def collect_actions(steps: Iterable) -> np.ndarray:
    actions = []
    for step in steps:
        actions.append(np.asarray(tensor_to_numpy(step["action"]), dtype=np.float32).reshape(-1)[:7])
    return np.stack(actions, axis=0).astype(np.float32) if actions else np.zeros((0, 7), dtype=np.float32)


def subset_targets(
    token_feat: torch.Tensor,
    pos: torch.Tensor,
    cam: torch.Tensor,
    teacher: torch.Tensor,
    keep_ratios: List[float],
    args,
    device: torch.device,
) -> torch.Tensor:
    mmr_args = SimpleNamespace(
        redundancy_mode=args.subset_redundancy_mode,
        lambda_redundancy=float(args.subset_lambda_redundancy),
        candidate_ratio=float(args.subset_candidate_ratio),
        density_top_r=int(args.subset_density_top_r),
        spatial_sigma=float(args.subset_spatial_sigma),
    )
    feat = token_feat.to(device=device, dtype=torch.float32, non_blocking=True)
    pos_d = pos.to(device=device, dtype=torch.float32, non_blocking=True)
    cam_d = cam.to(device=device, dtype=torch.long, non_blocking=True)
    score = teacher.to(device=device, dtype=torch.float32, non_blocking=True)
    score = torch.nan_to_num(score.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = score.min(), score.max()
    score = (score - lo) / (hi - lo).clamp_min(1e-8) if not torch.isclose(lo, hi) else torch.zeros_like(score)
    masks = []
    for keep in keep_ratios:
        masks.append(select_mmr_mask(feat, pos_d, score, cam_d, float(keep), mmr_args).float().cpu())
    return torch.stack(masks, dim=0).to(dtype=torch.float16)


class CacheWriter:
    def __init__(self, output_dir: Path, args, version: str, keep_ratios: List[float]) -> None:
        self.out = output_dir
        self.args = args
        self.version = version
        self.keep_ratios = keep_ratios
        if self.out.exists() and args.overwrite:
            shutil.rmtree(self.out)
        elif self.out.exists() and not args.overwrite:
            raise FileExistsError(f"{self.out} exists; pass --overwrite")
        self.shard_dir = self.out / "shards"
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.items = []
        self.index = {
            "version": f"openvla_oft_stageaware_{version}_gate_feature_cache_v1",
            "created_unix": time.time(),
            "generated_together_with_labels": True,
            "cache_dtype": args.cache_dtype,
            "shard_size": int(args.cache_shard_size),
            "subset_keep_ratios": keep_ratios,
            "subset_redundancy": {
                "lambda_redundancy": float(args.subset_lambda_redundancy),
                "candidate_ratio": float(args.subset_candidate_ratio),
                "redundancy_mode": str(args.subset_redundancy_mode),
                "density_top_r": int(args.subset_density_top_r),
                "spatial_sigma": float(args.subset_spatial_sigma),
            },
            "shards": [],
        }
        write_json(self.out / "args.json", vars(args))

    def append(self, item: Dict) -> None:
        self.items.append(item)
        if len(self.items) >= int(self.args.cache_shard_size):
            self.flush()

    def flush(self) -> None:
        if not self.items:
            return
        shard_path = self.shard_dir / f"shard_{len(self.index['shards']):05d}.pt"
        batch = {}
        for key in ["token_feat", "pos", "cam_id", "instr_embed", "state", "teacher", "subset_teacher"]:
            batch[key] = torch.stack([it[key] for it in self.items], dim=0)
        batch["subset_keep_ratios"] = torch.tensor(self.keep_ratios, dtype=torch.float32)
        batch["meta"] = [it["meta"] for it in self.items]
        torch.save(batch, shard_path)
        info = {
            "file": shard_path.name,
            "num_samples": len(self.items),
            "token_dim": int(batch["token_feat"].shape[-1]),
            "num_tokens": int(batch["token_feat"].shape[1]),
            "first": batch["meta"][0],
            "last": batch["meta"][-1],
            "has_subset_teacher": True,
        }
        self.index["shards"].append(info)
        write_json(self.out / "index.partial.json", self.index)
        print(f"[cache_shard][{self.version}] " + json.dumps(info, ensure_ascii=False), flush=True)
        self.items = []

    def close(self) -> None:
        self.flush()
        self.index["num_records"] = int(sum(s["num_samples"] for s in self.index["shards"]))
        write_json(self.out / "index.json", self.index)
        partial = self.out / "index.partial.json"
        if partial.exists():
            partial.unlink()
        print(f"[DONE][{self.version}] cache -> {self.out / 'index.json'}", flush=True)


def make_cache_item(model, rec: Dict, token_feat: torch.Tensor, instr_embed: torch.Tensor, state: torch.Tensor, args, keep_ratios, device):
    token_cpu = token_feat.detach().cpu().to(cache_torch_dtype(args.cache_dtype))
    pos, cam = make_gate_metadata(int(token_cpu.shape[0]), model.num_images, torch.device("cpu"))
    teacher = torch.tensor(normalized_teacher_scores(rec), dtype=torch.float32)
    subset = subset_targets(token_cpu.float(), pos, cam, teacher, keep_ratios, args, device)
    return {
        "token_feat": token_cpu,
        "pos": pos,
        "cam_id": cam,
        "instr_embed": instr_embed.detach().cpu().to(cache_torch_dtype(args.cache_dtype)),
        "state": state.detach().cpu().to(torch.float32)[:8],
        "teacher": teacher,
        "subset_teacher": subset,
        "meta": {
            "suite": rec["suite"],
            "episode_index": int(rec["episode_index"]),
            "step_index": int(rec["step_index"]),
            "sample_rank_in_episode": int(rec["sample_rank_in_episode"]),
            "sampling_reason": rec.get("sampling_reason", ""),
            "num_vis_tokens": int(rec["num_vis_tokens"]),
        },
    }


def build_record(args, suite, dataset_name, ds_path, ep_idx, step_idx, steps, payload, grad, sample, checkpoint_path, version, expert=None):
    norms = normalize_scores(grad["scores"])
    images = payload["images"]
    rec = {
        "schema_version": f"openvla_oft_stageaware_{version}",
        "label_type": "teacher_pred_action_gradient_prenorm_hidden"
        if version == "v1_self_action"
        else "expert_residual_action_gradient_prenorm_hidden",
        "source_type": "rlds_demo_episode",
        "success_assumption": "expert_demo_success",
        "suite": suite,
        "source_suite": suite,
        "dataset_name": dataset_name,
        "rlds_path": ds_path,
        "episode_index": int(ep_idx),
        "episode_id": int(ep_idx),
        "step_index": int(step_idx),
        "episode_num_steps": int(len(steps)),
        "sample_rank_in_episode": int(sample.rank),
        "samples_per_episode": int(sample.target_count),
        "sampling_strategy": "stageaware",
        "sampling_reason": sample.reason,
        "sampling_target_count": int(sample.target_count),
        "sampling_actual_count": int(sample.actual_count),
        "sampling_short_trajectory": bool(sample.short_trajectory),
        "task_id": int(ep_idx % 10),
        "language_instruction": payload["instruction"],
        "instruction": payload["instruction"],
        "state": payload["state"].astype(np.float32),
        "image_names": ["agentview", "wrist"],
        "image_shapes": [list(x.shape) for x in images],
        "image_sha1": [image_sha1(x) for x in images],
        "image_storage": args.image_storage,
        "images": [encode_image_jpg(x) for x in images] if args.image_storage == "jpg" else None,
        "num_vis_tokens": int(grad["num_vis_tokens"]),
        "causal_scores": norms["raw"],
        "causal_scores_raw": norms["raw"],
        "causal_scores_sum_norm": norms["sum_norm"],
        "causal_scores_max_norm": norms["max_norm"],
        "causal_scores_log1p_sum_norm": norms["log1p_sum_norm"],
        "full_action": grad["normalized_action"],
        "teacher_action": grad["normalized_action"],
        "objective": "self_l2_sum" if version == "v1_self_action" else "expert_residual_l2_sum",
        "objective_value": float(grad["objective_value"]),
        "label_version": version,
        "gradient_target": "projected_vision_embeddings",
        "hidden_alignment": "openvla_language_model_prenorm_hidden",
        "checkpoint_path": checkpoint_path,
        "created_at_unix": time.time(),
        "action_attention_scores": grad["action_attention_scores"],
        "text_attention_scores": grad["text_attention_scores"],
        "vl_semantic_attention_scores": grad["vl_semantic_attention_scores"],
    }
    if expert is not None:
        rec.update(expert)
        rec["residual_action_norm"] = grad["normalized_action"] - expert["expert_action_norm"]
    return rec


def compute_unified_gradients(model, payload, expert, args) -> Dict:
    # Keep the original OpenVLA-OFT memory behavior.  A single retained graph
    # for both V1 and V2 gradients OOMs on 24GB cards, while the legacy
    # one-backward-per-label path is stable.
    grad_v1 = model.gradient_scores(
        payload["images"],
        payload["instruction"],
        payload["state"],
        objective="self_l2_sum",
        expert_action_norm=None,
        expert_valid_mask=None,
        compute_attention=not args.no_attention,
    )
    model.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    grad_v2 = model.gradient_scores(
        payload["images"],
        payload["instruction"],
        payload["state"],
        objective="expert_residual_l2_sum",
        expert_action_norm=expert["expert_action_norm"],
        expert_valid_mask=expert["expert_action_valid_mask"],
        compute_attention=False,
    )

    common = {
        "normalized_action": grad_v1["normalized_action"],
        "num_vis_tokens": int(grad_v1["num_vis_tokens"]),
        "token_feat": grad_v1["gate_token_features"].detach().float().cpu(),
        "instr_embed": grad_v1["gate_instr_embed"].detach().float().cpu(),
        "state": grad_v1["gate_state"].detach().float().cpu(),
        "action_attention_scores": grad_v1["action_attention_scores"],
        "text_attention_scores": grad_v1["text_attention_scores"],
        "vl_semantic_attention_scores": grad_v1["vl_semantic_attention_scores"],
    }
    return {
        "v1": {
            **common,
            "scores": np.asarray(grad_v1["causal_scores"], dtype=np.float32),
            "objective_value": float(grad_v1["objective_value"]),
        },
        "v2": {
            **common,
            "scores": np.asarray(grad_v2["causal_scores"], dtype=np.float32),
            "objective_value": float(grad_v2["objective_value"]),
        },
    }


def build_v3_records(args, suite: str, v1_records: List[Dict], v2_records: List[Dict]):
    out = []
    rank_corrs = []
    overlap_03 = []
    overlap_01 = []
    for i, (v1, v2) in enumerate(zip(v1_records, v2_records)):
        self_scores = np.asarray(v1["causal_scores_raw"], dtype=np.float32)
        residual_scores = np.asarray(v2["causal_scores_raw"], dtype=np.float32)
        residual_error = float(v2.get("objective_value", 0.0))
        self_rank = rank_norm_scores(self_scores)
        residual_rank = rank_norm_scores(residual_scores)
        mixed = 0.5 * self_rank + 0.5 * residual_rank
        norms = normalize_scores(mixed)
        corr = rank_corr(self_scores, residual_scores)
        ov03 = topk_overlap(self_scores, residual_scores, 0.3)
        ov01 = topk_overlap(self_scores, residual_scores, 0.1)
        rec = dict(v1)
        rec.update(
            {
                "schema_version": "openvla_oft_stageaware_v3mix_ranknorm_v1",
                "label_type": "rank_normalized_blend_self_action_and_expert_residual",
                "label_version": "v3mix_ranknorm_stageaware",
                "objective": "v3mix_0p5_ranknorm_v1_plus_0p5_ranknorm_v2",
                "objective_value": float(0.5 * float(v1["objective_value"]) + 0.5 * residual_error),
                "causal_scores": norms["raw"],
                "causal_scores_raw": norms["raw"],
                "causal_scores_sum_norm": norms["sum_norm"],
                "causal_scores_max_norm": norms["max_norm"],
                "causal_scores_log1p_sum_norm": norms["log1p_sum_norm"],
                "causal_scores_self_raw": self_scores,
                "causal_scores_residual_raw": residual_scores,
                "causal_scores_self_ranknorm": self_rank,
                "causal_scores_residual_ranknorm": residual_rank,
                "self_objective_value": float(v1["objective_value"]),
                "residual_objective_value": residual_error,
                "residual_error": residual_error,
                "mixed_label_info": {
                    "blend": "0.5_ranknorm_v1_plus_0.5_ranknorm_v2",
                    "weight_v1": 0.5,
                    "weight_v2": 0.5,
                    "calibration_source": "none_fixed_ranknorm_blend",
                    "source_v1_objective": v1.get("objective"),
                    "source_v2_objective": v2.get("objective"),
                    "self_res_rank_corr": corr,
                    "self_res_overlap_keep_0.3": ov03,
                    "self_res_overlap_keep_0.1": ov01,
                },
                "expert_action_raw": v2.get("expert_action_raw"),
                "expert_action_norm": v2.get("expert_action_norm"),
                "expert_action_valid_mask": v2.get("expert_action_valid_mask"),
                "residual_action_norm": v2.get("residual_action_norm"),
            }
        )
        out.append(rec)
        rank_corrs.append(float(corr))
        overlap_03.append(float(ov03))
        overlap_01.append(float(ov01))
    return out, {
        "blend": "0.5_ranknorm_v1_plus_0.5_ranknorm_v2",
        "weight_v1": 0.5,
        "weight_v2": 0.5,
        "rank_corr_mean": float(np.mean(rank_corrs)) if rank_corrs else 0.0,
        "self_res_overlap_keep_0.3_mean": float(np.mean(overlap_03)) if overlap_03 else 0.0,
        "self_res_overlap_keep_0.1_mean": float(np.mean(overlap_01)) if overlap_01 else 0.0,
    }


def build_v3_record(v1: Dict, v2: Dict) -> Dict:
    self_scores = np.asarray(v1["causal_scores_raw"], dtype=np.float32)
    residual_scores = np.asarray(v2["causal_scores_raw"], dtype=np.float32)
    residual_error = float(v2.get("objective_value", 0.0))
    self_rank = rank_norm_scores(self_scores)
    residual_rank = rank_norm_scores(residual_scores)
    mixed = 0.5 * self_rank + 0.5 * residual_rank
    norms = normalize_scores(mixed)
    corr = rank_corr(self_scores, residual_scores)
    ov03 = topk_overlap(self_scores, residual_scores, 0.3)
    ov01 = topk_overlap(self_scores, residual_scores, 0.1)
    rec = dict(v1)
    rec.update(
        {
            "schema_version": "openvla_oft_stageaware_v3mix_ranknorm_v1",
            "label_type": "rank_normalized_blend_self_action_and_expert_residual",
            "label_version": "v3mix_ranknorm_stageaware",
            "objective": "v3mix_0p5_ranknorm_v1_plus_0p5_ranknorm_v2",
            "objective_value": float(0.5 * float(v1["objective_value"]) + 0.5 * residual_error),
            "causal_scores": norms["raw"],
            "causal_scores_raw": norms["raw"],
            "causal_scores_sum_norm": norms["sum_norm"],
            "causal_scores_max_norm": norms["max_norm"],
            "causal_scores_log1p_sum_norm": norms["log1p_sum_norm"],
            "causal_scores_self_raw": self_scores,
            "causal_scores_residual_raw": residual_scores,
            "causal_scores_self_ranknorm": self_rank,
            "causal_scores_residual_ranknorm": residual_rank,
            "self_objective_value": float(v1["objective_value"]),
            "residual_objective_value": residual_error,
            "residual_error": residual_error,
            "mixed_label_info": {
                "blend": "0.5_ranknorm_v1_plus_0.5_ranknorm_v2",
                "weight_v1": 0.5,
                "weight_v2": 0.5,
                "calibration_source": "none_fixed_ranknorm_blend",
                "source_v1_objective": v1.get("objective"),
                "source_v2_objective": v2.get("objective"),
                "self_res_rank_corr": corr,
                "self_res_overlap_keep_0.3": ov03,
                "self_res_overlap_keep_0.1": ov01,
            },
            "expert_action_raw": v2.get("expert_action_raw"),
            "expert_action_norm": v2.get("expert_action_norm"),
            "expert_action_valid_mask": v2.get("expert_action_valid_mask"),
            "residual_action_norm": v2.get("residual_action_norm"),
        }
    )
    return rec


def build_v3_cache_from_v1(cache_v1: Path, cache_v3: Path, v3_records: List[Dict], args, keep_ratios: List[float]) -> None:
    writer = CacheWriter(cache_v3, args, "v3mix", keep_ratios)
    rec_iter = iter(v3_records)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for info in json.loads((cache_v1 / "index.json").read_text(encoding="utf-8"))["shards"]:
        shard = torch.load(cache_v1 / "shards" / info["file"], map_location="cpu", weights_only=False)
        for i in range(int(shard["token_feat"].shape[0])):
            rec = next(rec_iter)
            item = make_cache_item(
                SimpleNamespace(num_images=2),
                rec,
                shard["token_feat"][i].float(),
                shard["instr_embed"][i].float(),
                shard["state"][i].float(),
                args,
                keep_ratios,
                device,
            )
            writer.append(item)
    writer.close()


def generate_suite(args, suite: str, keep_ratios: List[float]) -> Dict:
    out = Path(args.output_dir)
    cache_root = Path(args.cache_output_root)
    for sub in ["labels_v1", "labels_v2", "labels_v3mix"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    label_paths = {
        "v1": out / "labels_v1" / f"gradient_labels_{suite}.pkl",
        "v2": out / "labels_v2" / f"gradient_labels_{suite}.pkl",
        "v3": out / "labels_v3mix" / f"gradient_labels_{suite}.pkl",
    }
    if not args.overwrite:
        for p in label_paths.values():
            if p.exists():
                raise FileExistsError(f"{p} exists; pass --overwrite")

    checkpoint_path = checkpoint_for_suite(suite, args.pretrained_checkpoint)
    cache_versions = {x.strip() for x in args.cache_versions.replace(",", " ").split() if x.strip()}
    unknown_cache_versions = cache_versions - {"v1", "v2", "v3mix"}
    if unknown_cache_versions:
        raise ValueError(f"Unknown --cache_versions entries: {sorted(unknown_cache_versions)}")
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
    cache_v1 = CacheWriter(cache_root / "feature_cache_v1" / suite, args, "v1", keep_ratios) if "v1" in cache_versions else None
    cache_v2 = CacheWriter(cache_root / "feature_cache_v2" / suite, args, "v2", keep_ratios) if "v2" in cache_versions else None
    cache_v3 = CacheWriter(cache_root / "feature_cache_v3mix" / suite, args, "v3mix", keep_ratios) if "v3mix" in cache_versions else None

    v1_records, v2_records, v3_records = [], [], []
    failures = 0
    candidates = 0
    reason_counts = Counter()
    short_episodes = 0
    default_episode_counts = {
        "libero_spatial": 432,
        "libero_object": 454,
        "libero_goal": 428,
        "libero_10": 379,
    }
    scaled_episode_count = int(args.episode_count_for_scaling or default_episode_counts.get(suite, 0) or 1)
    scaled_target_total = int(args.target_states_per_suite or 0)

    def target_for_episode(ep_index: int) -> int | None:
        if scaled_target_total <= 0:
            return None
        if scaled_episode_count <= 0:
            return None
        base = scaled_target_total // scaled_episode_count
        rem = scaled_target_total % scaled_episode_count
        local_idx = max(0, int(ep_index))
        extra = 1 if int((local_idx + 1) * rem / scaled_episode_count) > int(local_idx * rem / scaled_episode_count) else 0
        return min(target_count(suite), max(0, int(base + extra)))

    pbar = tqdm(enumerate(ds), desc=f"{suite} stageaware unified", dynamic_ncols=True)
    subset_device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    processed_episodes = 0
    for ep_idx, episode in pbar:
        if int(ep_idx) < int(args.start_episode_index):
            continue
        if args.max_episodes_per_suite is not None and processed_episodes >= int(args.max_episodes_per_suite):
            break
        processed_episodes += 1
        steps = list(episode["steps"])
        actions = collect_actions(steps)
        samples = sample_stageaware_frames(
            actions,
            suite,
            args.skip_first_steps,
            args.skip_last_steps,
            target_override=target_for_episode(int(ep_idx)),
        )
        if samples and samples[0].short_trajectory:
            short_episodes += 1
        for sample in samples:
            if args.max_states_per_suite is not None and len(v1_records) >= args.max_states_per_suite:
                break
            candidates += 1
            reason_counts[sample.reason] += 1
            payload = extract_step_payload(steps[int(sample.index)])
            if payload is None:
                failures += 1
                continue
            expert = expert_action_chunk(steps, int(sample.index), model.chunk_len, action_stats, args.expert_norm_mode)
            try:
                grads = compute_unified_gradients(model, payload, expert, args)
                rec_v1 = build_record(
                    args, suite, dataset_name, ds_path, ep_idx, int(sample.index), steps, payload,
                    grads["v1"], sample, checkpoint_path, "v1_self_action", expert=None,
                )
                rec_v2 = build_record(
                    args, suite, dataset_name, ds_path, ep_idx, int(sample.index), steps, payload,
                    grads["v2"], sample, checkpoint_path, "v2_expert_residual", expert=expert,
                )
                v1_records.append(rec_v1)
                v2_records.append(rec_v2)
                rec_v3 = build_v3_record(rec_v1, rec_v2)
                v3_records.append(rec_v3)
                if cache_v1 is not None:
                    cache_v1.append(make_cache_item(model, rec_v1, grads["v1"]["token_feat"], grads["v1"]["instr_embed"], grads["v1"]["state"], args, keep_ratios, subset_device))
                if cache_v2 is not None:
                    cache_v2.append(make_cache_item(model, rec_v2, grads["v2"]["token_feat"], grads["v2"]["instr_embed"], grads["v2"]["state"], args, keep_ratios, subset_device))
                if cache_v3 is not None:
                    cache_v3.append(make_cache_item(model, rec_v3, grads["v1"]["token_feat"], grads["v1"]["instr_embed"], grads["v1"]["state"], args, keep_ratios, subset_device))
            except Exception as exc:
                failures += 1
                print(f"[WARN] {suite} ep={ep_idx} step={int(sample.index)} failed: {exc}", flush=True)
            model.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            pbar.set_postfix(labels=len(v1_records), failures=failures)
        if args.max_states_per_suite is not None and len(v1_records) >= args.max_states_per_suite:
            break

    if cache_v1 is not None:
        cache_v1.close()
    if cache_v2 is not None:
        cache_v2.close()
    if cache_v3 is not None:
        cache_v3.close()
    _, mix_summary = build_v3_records(args, suite, v1_records, v2_records)
    if "v3mix" in cache_versions and cache_v3 is None and "v1" in cache_versions:
        build_v3_cache_from_v1(cache_root / "feature_cache_v1" / suite, cache_root / "feature_cache_v3mix" / suite, v3_records, args, keep_ratios)

    write_pickle(label_paths["v1"], v1_records)
    write_pickle(label_paths["v2"], v2_records)
    write_pickle(label_paths["v3"], v3_records)
    summaries = {}
    for name, records, objective, extra in [
        ("v1", v1_records, "self_l2_sum", {}),
        ("v2", v2_records, "expert_residual_l2_sum", {}),
        ("v3", v3_records, "v3mix_0p5_ranknorm_v1_plus_0p5_ranknorm_v2", mix_summary),
    ]:
        summary = {
            "schema_version": f"openvla_oft_stageaware_unified_{name}",
            "suite": suite,
            "num_labels": len(records),
            "num_failures": failures,
            "num_candidates": candidates,
            "objective": objective,
            "pretrained_checkpoint": checkpoint_path,
            "sampling_strategy": "stageaware",
            "sampling_target_per_episode": target_count(suite),
            "sampling_reason_counts": dict(reason_counts),
            "short_episodes": int(short_episodes),
            "num_vis_tokens": int(records[0]["num_vis_tokens"]) if records else None,
            **extra,
        }
        write_json(out / f"labels_{name if name != 'v3' else 'v3mix'}" / f"gradient_labels_{suite}_summary.json", summary)
        summaries[name] = summary
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[DONE] {suite}: v1/v2/v3 labels={len(v1_records)} failures={failures}", flush=True)
    return summaries


def merge_version_cache(cache_root: Path, version: str) -> None:
    """Merge per-suite cache dirs into one training cache dir by copy."""
    src_root = cache_root / version
    dst = cache_root / f"{version}_merged"
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "shards").mkdir(parents=True, exist_ok=True)
    out_index = {"version": f"openvla_oft_stageaware_unified_{version}_merged", "shards": []}
    total = 0
    for suite_dir in sorted(src_root.glob("libero_*")):
        index = json.loads((suite_dir / "index.json").read_text(encoding="utf-8"))
        for info in index["shards"]:
            src = suite_dir / "shards" / info["file"]
            name = f"{suite_dir.name}_{info['file']}"
            target = dst / "shards" / name
            shutil.copy2(src, target)
            new_info = dict(info)
            new_info["file"] = name
            out_index["shards"].append(new_info)
            total += int(info["num_samples"])
        for key in ["subset_keep_ratios", "subset_redundancy"]:
            if key in index:
                out_index[key] = index[key]
    out_index["num_records"] = total
    write_json(dst / "index.json", out_index)


def main():
    args = parse_args()
    keep_ratios = parse_float_list(args.subset_keep_ratios)
    out = Path(args.output_dir)
    cache_root = Path(args.cache_output_root)
    out.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    write_json(out / "args.json", vars(args))
    all_summaries = {}
    for suite in args.suites:
        all_summaries[suite] = generate_suite(args, suite, keep_ratios)
    write_json(out / "global_summary.json", {"suites": all_summaries, "args": vars(args)})
    cache_versions = {x.strip() for x in args.cache_versions.replace(",", " ").split() if x.strip()}
    for version in ["feature_cache_v1", "feature_cache_v2", "feature_cache_v3mix"]:
        short = version.replace("feature_cache_", "")
        if short in cache_versions:
            merge_version_cache(cache_root, version)
    print(f"[DONE] merged caches under {cache_root}", flush=True)


if __name__ == "__main__":
    main()
