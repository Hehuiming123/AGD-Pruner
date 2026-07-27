#!/usr/bin/env python3
"""Generate OpenVLA-OFT gradient-sensitivity labels for V1/V2."""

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

from causal_pruning.common.gate import make_gate_metadata, normalized_teacher_scores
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
    p.add_argument("--version", choices=["v1_self_action", "v2_expert_residual"], required=True)
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--samples_per_episode", type=int, default=20)
    p.add_argument("--max_states_per_suite", type=int, default=None)
    p.add_argument("--skip_first_steps", type=int, default=0)
    p.add_argument("--skip_last_steps", type=int, default=0)
    p.add_argument("--objective", default=None)
    p.add_argument("--expert_norm_mode", choices=["q99", "bounds"], default="q99")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--no_attention", action="store_true", help="Skip expensive attention score computation (faster labels)")
    p.add_argument("--image_storage", choices=["none", "jpg"], default="jpg", help="Store images as JPEG bytes in labels")
    p.add_argument("--cache_output_dir", default=None, help="Optional: write Gate feature-cache shards while labels are generated.")
    p.add_argument("--cache_shard_size", type=int, default=1024)
    p.add_argument("--cache_dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def write_pickle(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    tmp.replace(path)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def encode_image_jpg(image: np.ndarray) -> bytes:
    import cv2
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode image")
    return encoded.tobytes()


def cache_torch_dtype(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


class StreamingFeatureCache:
    """Write the same shard schema as common/extract_feature_cache.py.

    The cache is optional and is only active when --cache_output_dir is given.
    It lets label generation reuse the prepared OpenVLA-OFT visual tokens instead
    of running a second pass through the frozen model.
    """

    def __init__(self, output_dir: str | None, args) -> None:
        self.enabled = bool(output_dir)
        self.args = args
        self.items = []
        self.index = None
        if not self.enabled:
            return
        self.out = Path(output_dir)
        if self.out.exists() and args.overwrite:
            import shutil

            shutil.rmtree(self.out)
        elif self.out.exists() and not args.overwrite:
            raise FileExistsError(f"{self.out} exists; pass --overwrite")
        self.shard_dir = self.out / "shards"
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.index = {
            "version": "openvla_oft_gate_feature_cache_v1",
            "created_unix": time.time(),
            "generated_together_with_labels": True,
            "label_dir": args.output_dir,
            "suites": list(args.suites),
            "cache_dtype": args.cache_dtype,
            "shard_size": int(args.cache_shard_size),
            "shards": [],
        }
        write_json(self.out / "args.json", vars(args))

    def append(self, model: OpenVLAPruningModel, rec: dict, grad: dict) -> None:
        if not self.enabled:
            return
        token_feat = grad["gate_token_features"]
        n_vis = int(token_feat.shape[0])
        pos, cam = make_gate_metadata(n_vis, model.num_images, token_feat.device)
        self.items.append(
            {
                "token_feat": token_feat.detach().cpu().to(cache_torch_dtype(self.args.cache_dtype)),
                "pos": pos.detach().cpu(),
                "cam_id": cam.detach().cpu(),
                "instr_embed": grad["gate_instr_embed"].detach().cpu().to(cache_torch_dtype(self.args.cache_dtype)),
                "state": grad["gate_state"].detach().cpu().to(torch.float32)[:8],
                "teacher": torch.tensor(normalized_teacher_scores(rec), dtype=torch.float32),
                "meta": {
                    "suite": rec["suite"],
                    "episode_index": int(rec["episode_index"]),
                    "step_index": int(rec["step_index"]),
                    "num_vis_tokens": n_vis,
                },
            }
        )
        if len(self.items) >= int(self.args.cache_shard_size):
            self.flush()

    def flush(self) -> None:
        if not self.enabled or not self.items:
            return
        shard_path = self.shard_dir / f"shard_{len(self.index['shards']):05d}.pt"
        batch = {}
        for key in ["token_feat", "pos", "cam_id", "instr_embed", "state", "teacher"]:
            batch[key] = torch.stack([it[key] for it in self.items], dim=0)
        batch["meta"] = [it["meta"] for it in self.items]
        torch.save(batch, shard_path)
        info = {
            "file": shard_path.name,
            "num_samples": len(self.items),
            "token_dim": int(batch["token_feat"].shape[-1]),
            "num_tokens": int(batch["token_feat"].shape[1]),
            "first": batch["meta"][0],
            "last": batch["meta"][-1],
        }
        self.index["shards"].append(info)
        write_json(self.out / "index.partial.json", self.index)
        print("[cache_shard] " + json.dumps(info, ensure_ascii=False), flush=True)
        self.items = []

    def close(self) -> None:
        if not self.enabled:
            return
        self.flush()
        self.index["num_records"] = int(sum(s["num_samples"] for s in self.index["shards"]))
        write_json(self.out / "index.json", self.index)
        partial = self.out / "index.partial.json"
        if partial.exists():
            partial.unlink()
        print(f"[DONE] feature cache -> {self.out / 'index.json'}", flush=True)


def build_record(args, suite, dataset_name, ds_path, episode_index, step_index, steps, payload, grad, sample_rank, expert, checkpoint_path):
    import time
    norms = normalize_scores(grad["causal_scores"])
    images = payload["images"]
    rec = {
        # --- AGD-Pruner-compatible fields ---
        "schema_version": "openvla_oft_gradient_causal_v3_prenorm_corrected",
        "label_type": "teacher_pred_action_gradient_prenorm_hidden",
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
        "num_vis_tokens": int(grad["num_vis_tokens"]),
        "causal_scores": norms["raw"],
        "causal_scores_raw": norms["raw"],
        "causal_scores_sum_norm": norms["sum_norm"],
        "causal_scores_max_norm": norms["max_norm"],
        "causal_scores_log1p_sum_norm": norms["log1p_sum_norm"],
        "full_action": grad["normalized_action"],
        "teacher_action": grad["normalized_action"],
        "objective": args.objective,
        "objective_value": float(grad["objective_value"]),
        # --- OpenVLA-OFT specific ---
        "label_version": args.version,
        "gradient_target": "projected_vision_embeddings",
        "hidden_alignment": "openvla_language_model_prenorm_hidden",
        "checkpoint_path": checkpoint_path,
        "created_at_unix": time.time(),
        # --- Attention baselines ---
        "action_attention_scores": grad["action_attention_scores"],
        "text_attention_scores": grad["text_attention_scores"],
        "vl_semantic_attention_scores": grad["vl_semantic_attention_scores"],
    }
    if expert is not None:
        rec.update(expert)
        rec["residual_action_norm"] = grad["normalized_action"] - expert["expert_action_norm"]
    return rec


def main():
    args = parse_args()
    if args.objective is None:
        args.objective = "self_l2_sum" if args.version == "v1_self_action" else "expert_residual_l2_sum"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = StreamingFeatureCache(args.cache_output_dir, args)
    for suite in args.suites:
        checkpoint_path = checkpoint_for_suite(suite, args.pretrained_checkpoint)
        label_path = out_dir / f"gradient_labels_{suite}.pkl"
        summary_path = out_dir / f"gradient_labels_{suite}_summary.json"
        if label_path.exists() and not args.overwrite:
            raise FileExistsError(f"{label_path} exists; pass --overwrite")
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
        for ep_idx, episode in tqdm(enumerate(ds), desc=f"{suite} {args.version}", dynamic_ncols=True):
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
                    continue
                expert = None
                if args.version == "v2_expert_residual":
                    expert = expert_action_chunk(steps, int(step_idx), model.chunk_len, action_stats, args.expert_norm_mode)
                try:
                    grad = model.gradient_scores(
                        payload["images"],
                        payload["instruction"],
                        payload["state"],
                        objective=args.objective,
                        expert_action_norm=None if expert is None else expert["expert_action_norm"],
                        expert_valid_mask=None if expert is None else expert["expert_action_valid_mask"],
                        compute_attention=not args.no_attention,
                    )
                    rec = build_record(
                        args,
                        suite,
                        dataset_name,
                        ds_path,
                        ep_idx,
                        int(step_idx),
                        steps,
                        payload,
                        grad,
                        sample_rank,
                        expert,
                        checkpoint_path,
                    )
                    records.append(rec)
                    cache.append(model, rec, grad)
                except Exception as exc:
                    failures += 1
                    print(f"[WARN] {suite} ep={ep_idx} step={int(step_idx)} failed: {exc}", flush=True)
                model.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if args.max_states_per_suite is not None and len(records) >= args.max_states_per_suite:
                break
        write_pickle(label_path, records)
        summary = {
            "schema_version": f"openvla_oft_gradient_causal_{args.version}",
            "suite": suite,
            "num_labels": len(records),
            "num_failures": failures,
            "num_candidates": candidates,
            "objective": args.objective,
            "pretrained_checkpoint": checkpoint_path,
        }
        write_json(summary_path, summary)
        print(f"[DONE] {suite}: {len(records)} labels -> {label_path}")
    cache.close()


if __name__ == "__main__":
    main()
