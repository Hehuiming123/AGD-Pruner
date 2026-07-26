#!/usr/bin/env python3
"""Offline OpenVLA-OFT FastV action-MSE evaluation."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.fastv import run_fastv_in_layer
from causal_pruning.common.masks import mse
from causal_pruning.common.openvla_pruning_model import checkpoint_for_suite, OpenVLAPruningModel
from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", required=True, help="Used only for exact episode/step selection.")
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--num_states", type=int, default=512)
    p.add_argument("--keep_ratios", nargs="+", type=float, default=[0.9, 0.7, 0.5, 0.3])
    p.add_argument("--fastv_k", type=int, default=3)
    p.add_argument("--fastv_query_mode", choices=["last_action", "mean_action", "last_token"], default="last_token")
    p.add_argument("--global_topk", dest="per_camera", action="store_false")
    p.add_argument("--per_camera", dest="per_camera", action="store_true", default=False)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16")
    return p.parse_args()


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def aggregate(rows):
    grouped = defaultdict(list)
    for r in rows:
        key = f"{r['suite']}/{r['method']}/keep_{float(r['requested_keep_ratio']):.2f}"
        grouped[key].append(r)
    out = {}
    for k, vals in grouped.items():
        out[k] = {
            "n": len(vals),
            "mse": float(np.mean([v["mse"] for v in vals])),
            "score_s": float(np.mean([v["score_s"] for v in vals])),
            "pruned_forward_s": float(np.mean([v["pruned_forward_s"] for v in vals])),
            "kept_tokens": float(np.mean([v["kept_tokens"] for v in vals])),
        }
    return out


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    details_path = out_dir / "fastv_details.jsonl"
    with open(details_path, "w", encoding="utf-8") as f:
        for suite in args.suites:
            records = load_pickle(Path(args.label_dir) / f"gradient_labels_{suite}.pkl")[: args.num_states]
            model = OpenVLAPruningModel(
                checkpoint_for_suite(suite, args.pretrained_checkpoint),
                suite=suite,
                device=args.device,
                dtype=args.dtype,
            )
            by_episode = {}
            for state_idx, rec in enumerate(records):
                by_episode.setdefault(int(rec["episode_index"]), []).append((state_idx, rec))
            for recs in by_episode.values():
                recs.sort(key=lambda x: int(x[1]["step_index"]))
            _, _, ds = iter_rlds_episodes(args.data_dir, suite)
            pbar = tqdm(total=len(records), desc=f"{suite} FastV", dynamic_ncols=True)
            for ep_idx, episode in enumerate(ds):
                recs = by_episode.get(int(ep_idx))
                if not recs:
                    continue
                steps = list(episode["steps"])
                for state_idx, rec in recs:
                    payload = extract_step_payload(steps[int(rec["step_index"])])
                    prep = model.prepare(payload["images"], payload["instruction"], payload["state"])
                    full_action, full_s, _ = model.run_pruned(prep, np.ones(prep.n_vis, dtype=bool))
                    for keep in args.keep_ratios:
                        pred, pruned_s, kept, fastv_info = run_fastv_in_layer(
                            model,
                            prep,
                            prune_rate=1.0 - float(keep),
                            fastv_k=args.fastv_k,
                            query_mode=args.fastv_query_mode,
                            per_camera=args.per_camera,
                        )
                        row = {
                            "suite": suite,
                            "state_index": state_idx,
                            "method": "fastv",
                            "requested_keep_ratio": float(keep),
                            "mse": mse(pred, full_action),
                            "full_forward_s": float(full_s),
                            "score_s": 0.0,
                            "pruned_forward_s": float(pruned_s),
                            "kept_tokens": int(kept),
                            "keep_ratio_actual": float(kept / max(1, prep.n_vis)),
                            "fastv_k": int(args.fastv_k),
                            "fastv_query_mode": args.fastv_query_mode,
                            "per_camera": bool(args.per_camera),
                            "pruned_in_layer": bool(fastv_info["pruned_in_layer"]),
                        }
                        rows.append(row)
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                    pbar.update(1)
            pbar.close()
            del model
    summary = {"args": vars(args), "summary": aggregate(rows)}
    (out_dir / "fastv_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"summary: {out_dir / 'fastv_summary.json'}")


if __name__ == "__main__":
    main()
