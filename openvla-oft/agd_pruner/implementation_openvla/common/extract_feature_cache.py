#!/usr/bin/env python3
"""Extract frozen OpenVLA-OFT LM-before visual token features for Gate training."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.gate import make_gate_metadata, normalized_teacher_scores
from causal_pruning.common.openvla_pruning_model import checkpoint_for_suite, OpenVLAPruningModel
from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--shard_size", type=int, default=1024)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_records(label_dir, suites):
    rows = []
    for suite in suites:
        with open(Path(label_dir) / f"gradient_labels_{suite}.pkl", "rb") as f:
            rows.extend(pickle.load(f))
    rows.sort(key=lambda r: (r["suite"], r["episode_index"], r["step_index"]))
    return rows


def save_shard(path, items):
    batch = {}
    for k in ["token_feat", "pos", "cam_id", "instr_embed", "state", "teacher"]:
        batch[k] = torch.stack([it[k] for it in items], dim=0)
    batch["meta"] = [it["meta"] for it in items]
    torch.save(batch, path)
    return {"file": path.name, "num_samples": len(items)}


def main():
    args = parse_args()
    out = Path(args.output_dir)
    if out.exists() and args.overwrite:
        import shutil

        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    shard_dir = out / "shards"
    shard_dir.mkdir(exist_ok=True)
    records = load_records(args.label_dir, args.suites)
    index = {"args": vars(args), "num_records": len(records), "shards": []}
    items = []
    for suite in args.suites:
        suite_records = [r for r in records if r["suite"] == suite]
        if not suite_records:
            continue
        by_episode = {}
        for rec in suite_records:
            by_episode.setdefault(int(rec["episode_index"]), []).append(rec)
        for recs in by_episode.values():
            recs.sort(key=lambda r: int(r["step_index"]))
        ckpt = checkpoint_for_suite(suite, args.pretrained_checkpoint)
        model = OpenVLAPruningModel(ckpt, suite=suite, device=args.device, dtype=args.dtype)
        _, _, ds = iter_rlds_episodes(args.data_dir, suite)
        pbar = tqdm(total=len(suite_records), desc=f"{suite} feature-cache", dynamic_ncols=True)
        for ep_idx, episode in enumerate(ds):
            recs = by_episode.get(int(ep_idx))
            if not recs:
                continue
            steps = list(episode["steps"])
            for rec in recs:
                payload = extract_step_payload(steps[int(rec["step_index"])])
                prep = model.prepare(payload["images"], payload["instruction"], payload["state"])
                pos, cam = make_gate_metadata(prep.n_vis, model.num_images, prep.projected_vision.device)
                items.append(
                    {
                        "token_feat": prep.projected_vision[0, : prep.n_vis].detach().cpu().half(),
                        "pos": pos.cpu(),
                        "cam_id": cam.cpu(),
                        "instr_embed": prep.instr_embed[0].detach().cpu().half(),
                        "state": torch.tensor(prep.proprio if prep.proprio is not None else payload["state"], dtype=torch.float32)[:8],
                        "teacher": torch.tensor(normalized_teacher_scores(rec), dtype=torch.float32),
                        "meta": {
                            "suite": suite,
                            "episode_index": int(rec["episode_index"]),
                            "step_index": int(rec["step_index"]),
                            "num_vis_tokens": int(prep.n_vis),
                        },
                    }
                )
                pbar.update(1)
                if len(items) >= args.shard_size:
                    shard_path = shard_dir / f"shard_{len(index['shards']):05d}.pt"
                    info = save_shard(shard_path, items)
                    index["shards"].append(info)
                    items = []
                    (out / "index.partial.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
        pbar.close()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if items:
        shard_path = shard_dir / f"shard_{len(index['shards']):05d}.pt"
        index["shards"].append(save_shard(shard_path, items))
    (out / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"[DONE] cache -> {out / 'index.json'}")


if __name__ == "__main__":
    main()
