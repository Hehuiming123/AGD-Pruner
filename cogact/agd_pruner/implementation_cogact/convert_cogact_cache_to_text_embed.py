#!/usr/bin/env python3
"""Rewrite CogACT feature cache conditioning from cognition to prompt embedding.

The existing gradient labels remain valid: V1/V2/V3mix are gradients of the
final denoised action with respect to projected visual tokens.  This script only
changes the auxiliary Gate input `instr_embed` so the online Gate can be scored
before the pruned LLM/cognition pass.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch


STARVLA_ROOT = Path("..")
COGACT_ROOT = Path(".")
if not COGACT_ROOT.exists():
    COGACT_ROOT = STARVLA_ROOT / "openvla-oft" / "CogACT"
for p in (str(STARVLA_ROOT), str(COGACT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from code_for_analysis.cogact_pruning.cogact_full_action_utils import prompt_text_embedding  # noqa: E402
from vla import load_vla  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--output_cache_dir", required=True)
    p.add_argument("--ckpt", default="checkpoints/CogACT-Base/checkpoints/CogACT-Base.pt")
    p.add_argument("--action_model_type", default="DiT-B")
    p.add_argument("--future_action_window_size", type=int, default=15)
    p.add_argument("--action_dim", type=int, default=7)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    src = Path(args.cache_dir)
    dst = Path(args.output_cache_dir)
    dst_shards = dst / "shards"
    dst_shards.mkdir(parents=True, exist_ok=True)

    index = json.loads((src / "index.json").read_text())
    vla = load_vla(
        args.ckpt,
        load_for_training=False,
        action_model_type=args.action_model_type,
        future_action_window_size=args.future_action_window_size,
        action_dim=args.action_dim,
    )
    vla.eval()

    embed_cache: dict[str, torch.Tensor] = {}
    new_shards = []
    total = 0
    for si, shard in enumerate(index["shards"]):
        data = torch.load(src / "shards" / shard["file"], map_location="cpu", weights_only=False)
        records = data["records"]
        for rec in records:
            instr = rec["meta"].get("instruction") or rec["meta"].get("language_instruction")
            if not instr:
                raise KeyError(f"record missing instruction: {rec.get('meta', {})}")
            if instr not in embed_cache:
                embed_cache[instr] = prompt_text_embedding(vla, instr).detach().cpu().to(torch.float16)
            rec["instr_embed"] = embed_cache[instr].clone()
            rec["meta"]["gate_conditioning"] = "prompt_text_embedding_mean_input_tokens"
            rec["meta"]["gate_conditioning_note"] = "available before pruned LLM/cognition pass"
        out_file = shard["file"]
        tmp = dst_shards / f"{out_file}.tmp"
        torch.save({"schema_version": data.get("schema_version", "cogact_singleview_feature_cache_v1"), "records": records}, tmp)
        tmp.replace(dst_shards / out_file)
        new_shards.append({"file": out_file, "num_records": len(records)})
        total += len(records)
        print(f"[{si + 1}/{len(index['shards'])}] wrote {out_file} records={len(records)} total={total}", flush=True)

    new_index = dict(index)
    new_index["schema_version"] = "cogact_singleview_feature_cache_text_conditioned_index_v1"
    new_index["conditioning"] = "prompt_text_embedding_mean_input_tokens"
    new_index["num_records"] = total
    new_index["shards"] = new_shards
    (dst / "index.json").write_text(json.dumps(new_index, indent=2))
    for extra in ("episode_split_seed20260711.json", "episode_split_seed20260515.json"):
        p = src / extra
        if p.exists():
            shutil.copy2(p, dst / extra)
    print(f"[done] wrote text-conditioned cache to {dst} records={total} unique_instructions={len(embed_cache)}")


if __name__ == "__main__":
    main()
