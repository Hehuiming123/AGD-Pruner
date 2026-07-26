#!/usr/bin/env python3
"""Build compact PI0.5 RiskHead rows from feature cache, labels, and a Gate."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.modules.setdefault("numpy._core", np.core)
sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)

ROOT = Path(__file__).resolve().parents[2]
OPENVLA_OFT = ROOT / "openvla-oft"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(OPENVLA_OFT) not in sys.path:
    sys.path.insert(0, str(OPENVLA_OFT))

from causal_pruning.common.masks import topk_mask  # noqa: E402
from causal_pruning.common.risk import (  # noqa: E402
    EvidenceRiskConfig,
    risk_feature_dict,
    risk_feature_vector,
    selected_view_share,
)
from code_for_analysis.pi05_pruning.gate_aligned import load_pi05_gate_checkpoint  # noqa: E402
from code_for_analysis.pi05_pruning.token_selectors import per_view_topk_valid  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--label_dir", required=True)
    p.add_argument("--gate_checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--prune_rates", default="0.3,0.5,0.7,0.9")
    p.add_argument("--max_rows", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--risk_active_threshold", type=float, default=0.50)
    return p.parse_args()


def load_label_map(label_dir: Path) -> dict[int, np.ndarray]:
    with (label_dir / "gradient_labels_all.pkl").open("rb") as f:
        rows = pickle.load(f)
    return {
        int(r["dataset_index"]): np.asarray(r["causal_scores_log1p_sum_norm"], dtype=np.float32).reshape(-1)
        for r in rows
    }


def shard_files(cache_dir: Path) -> list[Path]:
    index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    return [cache_dir / "shards" / s["file"] for s in index["shards"]]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool).reshape(-1)
    b = np.asarray(b, dtype=bool).reshape(-1)
    u = np.logical_or(a, b).sum()
    if u <= 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / u)


@torch.no_grad()
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    label_map = load_label_map(Path(args.label_dir))
    gate, _ = load_pi05_gate_checkpoint(args.gate_checkpoint, device=args.device)
    gate.eval()
    prune_rates = [float(x) for x in args.prune_rates.replace(",", " ").split() if x.strip()]
    risk_cfg = EvidenceRiskConfig(active_threshold=float(args.risk_active_threshold))
    rows_x: list[np.ndarray] = []
    rows_y: list[np.ndarray] = []
    meta_rows = []

    for path in tqdm(shard_files(Path(args.cache_dir)), desc="pi05 risk rows"):
        shard = torch.load(path, map_location="cpu", weights_only=False)["records"]
        for rec in shard:
            dataset_index = int(rec["meta"]["dataset_index"])
            teacher = label_map.get(dataset_index)
            if teacher is None:
                continue
            valid = rec.get("valid_token_mask")
            if valid is None:
                valid = rec.get("meta", {}).get("visual_valid_mask")
            valid_np = np.asarray(valid, dtype=bool).reshape(-1) if valid is not None else np.ones_like(teacher, dtype=bool)
            feat = rec["token_feat"].float()
            pos = rec["pos"].float()
            cam = rec["cam_id"].long()
            instr = rec["instr_embed"].float()
            state = rec["state"].float()[:7]
            logits = gate(
                feat.unsqueeze(0).to(args.device),
                pos.unsqueeze(0).to(args.device),
                cam.unsqueeze(0).to(args.device),
                instr.unsqueeze(0).to(args.device),
                state.unsqueeze(0).to(args.device),
            )[0].detach().float().cpu().numpy()
            cam_np = cam.numpy()
            pos_np = pos.numpy()
            logits = np.where(valid_np, logits, -1e9)
            teacher = np.where(valid_np, teacher, 0.0)
            feat_norm = torch.nn.functional.normalize(feat, dim=-1)
            instr_norm = torch.nn.functional.normalize(instr, dim=-1)
            semantic_scores = (feat_norm @ instr_norm[: feat.shape[1]]).detach().cpu().numpy()
            for prune_rate in prune_rates:
                base = per_view_topk_valid(logits, cam_np, float(prune_rate), valid_np)
                oracle = per_view_topk_valid(teacher, cam_np, float(prune_rate), valid_np)
                features = risk_feature_dict(
                    logits,
                    base,
                    cam_np,
                    pos_np,
                    semantic_scores=semantic_scores,
                    token_features=feat,
                    config=risk_cfg,
                )
                x = risk_feature_vector(features).numpy().astype(np.float32, copy=False)
                redundancy = float(np.clip(1.0 - iou(base, oracle), 0.0, 1.0))
                view = float(np.clip(abs(selected_view_share(base, cam_np) - selected_view_share(oracle, cam_np)) * 2.0, 0.0, 1.0))
                semantic = float(np.clip(features.get("risk_semantic", 0.0), 0.0, 1.0))
                rows_x.append(x)
                rows_y.append(np.asarray([redundancy, view, semantic], dtype=np.float32))
                meta_rows.append((dataset_index, prune_rate))
                if args.max_rows is not None and len(rows_x) >= int(args.max_rows):
                    break
            if args.max_rows is not None and len(rows_x) >= int(args.max_rows):
                break
        if args.max_rows is not None and len(rows_x) >= int(args.max_rows):
            break

    if not rows_x:
        raise RuntimeError("No RiskHead rows were built.")
    x = np.stack(rows_x).astype(np.float32)
    y = np.stack(rows_y).astype(np.float32)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, x=x, y=y, meta=np.asarray(meta_rows, dtype=np.float32))
    tmp.replace(out)
    summary = {
        "schema_version": "pi05_risk_rows_v1",
        "num_rows": int(x.shape[0]),
        "x_shape": list(x.shape),
        "y_shape": list(y.shape),
        "cache_dir": args.cache_dir,
        "label_dir": args.label_dir,
        "gate_checkpoint": args.gate_checkpoint,
        "prune_rates": prune_rates,
    }
    out.with_suffix(out.suffix + ".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[PI05_RISK_ROWS_DONE] " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
