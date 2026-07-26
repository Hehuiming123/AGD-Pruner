#!/usr/bin/env python3
"""One-frame OpenVLA-OFT pruning inference smoke test.

This is a lightweight bridge between offline oracle code and online LIBERO eval:
it replays one RLDS frame, applies a selected pruning signal, and prints the
full/pruned normalized action MSE plus timing.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.gate import load_checkpoint, make_gate_metadata
from causal_pruning.common.masks import mse, random_mask, topk_mask
from causal_pruning.common.openvla_pruning_model import checkpoint_for_suite, OpenVLAPruningModel
from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", required=True)
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--state_index", type=int, default=0)
    p.add_argument("--method", choices=["gradient", "action_attention", "text_attention", "vl_semantic_attention", "random", "gate"], default="gradient")
    p.add_argument("--keep_ratio", type=float, default=0.3)
    p.add_argument("--gate_checkpoint", default=None)
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16")
    return p.parse_args()


def state_payload(data_dir, suite, episode_index, step_index):
    _, _, ds = iter_rlds_episodes(data_dir, suite)
    for i, ep in enumerate(ds):
        if i == int(episode_index):
            steps = list(ep["steps"])
            return extract_step_payload(steps[int(step_index)])
    raise IndexError((suite, episode_index, step_index))


def main() -> None:
    args = parse_args()
    with open(Path(args.label_dir) / f"gradient_labels_{args.suite}.pkl", "rb") as f:
        records = pickle.load(f)
    rec = records[args.state_index]
    payload = state_payload(args.data_dir, args.suite, rec["episode_index"], rec["step_index"])
    ckpt = checkpoint_for_suite(args.suite, args.pretrained_checkpoint)
    model = OpenVLAPruningModel(ckpt, suite=args.suite, device=args.device, dtype=args.dtype)
    prep = model.prepare(payload["images"], payload["instruction"], payload["state"])
    full, full_s, _ = model.run_pruned(prep, np.ones(prep.n_vis, dtype=bool))
    pos, cam = make_gate_metadata(prep.n_vis, model.num_images, prep.projected_vision.device)
    cam_np = cam.cpu().numpy()
    if args.method == "gate":
        if not args.gate_checkpoint:
            raise ValueError("--gate_checkpoint is required for method=gate")
        gate, _ = load_checkpoint(args.gate_checkpoint, device=args.device)
        logits = gate(
            prep.projected_vision[:, : prep.n_vis],
            pos.unsqueeze(0),
            cam.unsqueeze(0),
            prep.instr_embed,
            None if prep.proprio is None else torch.tensor(prep.proprio, device=prep.projected_vision.device).unsqueeze(0),
        )
        scores = logits.detach().float().cpu().numpy()[0]
        mask = topk_mask(scores, args.keep_ratio, cam_np, per_camera=True)
    elif args.method == "random":
        mask = random_mask(prep.n_vis, args.keep_ratio, cam_np, np.random.default_rng(0))
    else:
        key = {
            "gradient": "causal_scores_log1p_sum_norm",
            "action_attention": "action_attention_scores",
            "text_attention": "text_attention_scores",
            "vl_semantic_attention": "vl_semantic_attention_scores",
        }[args.method]
        mask = topk_mask(np.asarray(rec[key], dtype=np.float32), args.keep_ratio, cam_np, per_camera=True)
    pruned, pruned_s, kept = model.run_pruned(prep, mask)
    print(
        json.dumps(
            {
                "suite": args.suite,
                "state_index": args.state_index,
                "method": args.method,
                "keep_ratio": args.keep_ratio,
                "num_vis_tokens": prep.n_vis,
                "kept_tokens": kept,
                "mse_vs_full_normalized_action": mse(pruned, full),
                "full_forward_s": full_s,
                "pruned_forward_s": pruned_s,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
