#!/usr/bin/env python3
"""Taylor-chain sanity check for OpenVLA-OFT token scores.

Given the per-token oracle CSV from the physical-deletion experiment, this
script recomputes gradients on the same frames and candidate tokens.  It checks
whether projected token norms are comparable and whether the gradient-norm
label agrees with the first-order Taylor score |g_i^T z_i|.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch


SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def add_openvla_root(root: str) -> None:
    root_path = Path(root).resolve()
    if str(root_path) not in sys.path:
        sys.path.insert(0, str(root_path))


def rankdata_average(x: Sequence[float]) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    i = 0
    while i < x.size:
        j = i + 1
        while j < x.size and x[order[j]] == x[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def spearman_rho(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    ok = np.isfinite(a) & np.isfinite(b)
    a = a[ok]
    b = b[ok]
    if a.size < 2:
        return float("nan")
    ra = rankdata_average(a)
    rb = rankdata_average(b)
    da = ra - ra.mean()
    db = rb - rb.mean()
    denom = math.sqrt(float(np.dot(da, da) * np.dot(db, db)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(da, db) / denom)


def rank_norm(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if x.size <= 1:
        return np.zeros_like(x, dtype=np.float32)
    return ((rankdata_average(x) - 1.0) / max(1, x.size - 1)).astype(np.float32)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--openvla_root", default=".")
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--oracle_token_csv", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--expert_norm_mode", choices=["q99", "bounds"], default="q99")
    return p.parse_args()


def load_oracle_rows(path: Path) -> Dict[str, List[Dict[str, str]]]:
    by_suite: Dict[str, List[Dict[str, str]]] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_suite.setdefault(row["suite"], []).append(row)
    return by_suite


def load_payloads(data_dir: str, suite: str, targets: Sequence[Tuple[int, int]]):
    from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes

    target_by_ep: Dict[int, List[int]] = {}
    for ep_idx, step_idx in targets:
        target_by_ep.setdefault(int(ep_idx), []).append(int(step_idx))
    payloads = {}
    _, _, ds = iter_rlds_episodes(data_dir, suite)
    for ep_idx, ep in enumerate(ds):
        if ep_idx not in target_by_ep:
            continue
        steps = list(ep["steps"])
        for step_idx in sorted(target_by_ep[ep_idx]):
            payload = extract_step_payload(steps[step_idx])
            if payload is not None:
                payloads[(int(ep_idx), int(step_idx))] = (steps, payload)
        if len(payloads) >= len(targets):
            break
    return payloads


def coeff_var(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    mean = float(np.mean(x))
    if abs(mean) <= 1e-12:
        return float("nan")
    return float(np.std(x) / mean)


def gradient_vectors(model, prep, objective: str, expert_action_norm=None, expert_valid_mask=None) -> np.ndarray:
    model.zero_grad(set_to_none=True)
    projected = prep.projected_vision.detach().clone().requires_grad_(True)
    was_training = model.vla.language_model.training
    model.vla.language_model.train()
    out = None
    action = None
    loss = None
    try:
        with torch.enable_grad():
            out = model._forward_from_projected(prep, projected, output_attentions=False)
            action = out["normalized_action"].float()
            if objective == "expert_residual":
                target = torch.tensor(expert_action_norm, dtype=action.dtype, device=action.device).reshape_as(action)
                diff = action - target
                if expert_valid_mask is not None:
                    valid = torch.tensor(expert_valid_mask, dtype=action.dtype, device=action.device).reshape(1, -1, 1)
                    diff = diff * valid
                loss = diff.pow(2).sum()
            elif objective == "self_action":
                loss = action.pow(2).sum()
            else:
                raise ValueError(objective)
        loss.backward()
        grad = projected.grad.detach().float()[0, : prep.n_vis].cpu().numpy()
        return grad.astype(np.float32)
    finally:
        if not was_training:
            model.vla.language_model.eval()
        model.zero_grad(set_to_none=True)
        del projected
        try:
            del out, action, loss
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def summarize(rows: List[Dict[str, float]], out_dir: Path) -> None:
    metrics = [
        ("Token norm CV, candidates", "z_norm_cv_candidates"),
        ("Token norm CV, all visual tokens", "z_norm_cv_all"),
        ("Spearman s_fused vs t_fused", "rho_s_fused_t_fused"),
        ("Spearman t_fused vs oracle", "rho_t_fused_oracle"),
    ]
    summary = []
    for name, key in metrics:
        vals = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        summary.append(
            {
                "metric": name,
                "n": int(vals.size),
                "mean": float(np.mean(vals)) if vals.size else float("nan"),
                "se": float(np.std(vals, ddof=1) / math.sqrt(vals.size)) if vals.size > 1 else 0.0,
            }
        )
    with (out_dir / "taylor_chain_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "n", "mean", "se"])
        writer.writeheader()
        writer.writerows(summary)
    (out_dir / "taylor_chain_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["| Metric | Value (mean +/- SE) |", "|---|---:|"]
    for r in summary:
        lines.append(f"| {r['metric']} | {r['mean']:.3f} +/- {r['se']:.3f} |")
    (out_dir / "taylor_chain_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def compute_directional_oir(token_rows: List[Dict[str, object]], out_dir: Path) -> None:
    by_frame: Dict[str, List[Dict[str, object]]] = {}
    for row in token_rows:
        by_frame.setdefault(str(row["frame_uid"]), []).append(row)

    methods = [
        ("Fused", "fused_gradient_score"),
        ("Directional Taylor", "directional_taylor_score"),
        ("Ranker", "ranker_prediction_score"),
    ]
    keep_ratios = [0.10, 0.20, 0.30, 0.50, 0.70]
    per_frame_rows = []
    summary_rows = []
    for method, key in methods:
        for keep_ratio in keep_ratios:
            vals = []
            for frame_uid, rows in sorted(by_frame.items()):
                oracle = np.asarray([float(r["oracle_mse"]) for r in rows], dtype=np.float64)
                scores = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
                k = max(1, min(int(round(len(rows) * keep_ratio)), len(rows)))
                oracle_idx = np.argsort(-oracle, kind="mergesort")[:k]
                method_idx = np.argsort(-scores, kind="mergesort")[:k]
                denom = float(np.sum(oracle[oracle_idx]))
                numer = float(np.sum(oracle[method_idx]))
                oir = numer / denom if denom > 0 else float("nan")
                vals.append(oir)
                per_frame_rows.append(
                    {
                        "frame_uid": frame_uid,
                        "method": method,
                        "keep_ratio": keep_ratio,
                        "k": k,
                        "oracle_topk_sum": denom,
                        "method_topk_oracle_sum": numer,
                        "oir": oir,
                    }
                )
            arr = np.asarray(vals, dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            summary_rows.append(
                {
                    "method": method,
                    "keep_ratio": keep_ratio,
                    "n": int(arr.size),
                    "oir_mean": float(np.mean(arr)) if arr.size else float("nan"),
                    "oir_se": float(np.std(arr, ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0,
                }
            )

    with (out_dir / "directional_taylor_oir_per_frame.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_uid",
                "method",
                "keep_ratio",
                "k",
                "oracle_topk_sum",
                "method_topk_oracle_sum",
                "oir",
            ],
        )
        writer.writeheader()
        writer.writerows(per_frame_rows)

    with (out_dir / "directional_taylor_oir_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "keep_ratio", "n", "oir_mean", "oir_se"])
        writer.writeheader()
        writer.writerows(summary_rows)

    lines = ["| Method | Retention | OIR@K mean +/- SE |", "|---|---:|---:|"]
    for r in summary_rows:
        lines.append(f"| {r['method']} | {100 * r['keep_ratio']:.0f}% | {r['oir_mean']:.3f} +/- {r['oir_se']:.3f} |")
    (out_dir / "directional_taylor_oir_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main() -> None:
    args = parse_args()
    add_openvla_root(args.openvla_root)
    from causal_pruning.common.openvla_pruning_model import OpenVLAPruningModel, checkpoint_for_suite
    from causal_pruning.common.rlds_utils import expert_action_chunk

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_suite = load_oracle_rows(Path(args.oracle_token_csv))
    rows_out = []
    token_rows_out = []

    for suite in SUITES:
        suite_rows = by_suite.get(suite, [])
        if not suite_rows:
            continue
        frames: Dict[str, List[Dict[str, str]]] = {}
        for row in suite_rows:
            frames.setdefault(row["frame_uid"], []).append(row)
        targets = []
        for frame_rows in frames.values():
            targets.append((int(frame_rows[0]["episode_index"]), int(frame_rows[0]["step_index"])))
        payloads = load_payloads(args.data_dir, suite, targets)

        print(f"[{suite}] loading model for {len(frames)} frames", flush=True)
        model = OpenVLAPruningModel(
            checkpoint_for_suite(suite, args.pretrained_checkpoint),
            suite=suite,
            device=args.device,
            dtype=args.dtype,
        )
        action_stats = model.vla.norm_stats[model.cfg.unnorm_key]["action"]

        for frame_uid, frame_rows in sorted(frames.items()):
            ep_idx = int(frame_rows[0]["episode_index"])
            step_idx = int(frame_rows[0]["step_index"])
            steps, payload = payloads[(ep_idx, step_idx)]
            expert = expert_action_chunk(
                steps,
                step_idx,
                model.chunk_len,
                action_stats,
                mode=args.expert_norm_mode,
            )
            prep_self = model.prepare(payload["images"], payload["instruction"], payload["state"])
            z = prep_self.projected_vision.detach().float()[0, : prep_self.n_vis].cpu().numpy().astype(np.float32)
            g_self = gradient_vectors(model, prep_self, "self_action")
            prep_res = model.prepare(payload["images"], payload["instruction"], payload["state"])
            g_res = gradient_vectors(
                model,
                prep_res,
                "expert_residual",
                expert_action_norm=expert["expert_action_norm"],
                expert_valid_mask=expert["expert_action_valid_mask"],
            )

            s_self = np.linalg.norm(g_self, axis=-1)
            s_res = np.linalg.norm(g_res, axis=-1)
            s_fused = rank_norm(s_self) + rank_norm(s_res)
            t_self = np.abs(np.sum(g_self * z, axis=-1))
            t_res = np.abs(np.sum(g_res * z, axis=-1))
            t_fused = rank_norm(t_self) + rank_norm(t_res)
            cand = np.asarray([int(r["token_index"]) for r in frame_rows], dtype=np.int64)
            oracle = np.asarray([float(r["oracle_mse"]) for r in frame_rows], dtype=np.float64)
            z_norm = np.linalg.norm(z, axis=-1)
            for r, tok in zip(frame_rows, cand.tolist()):
                token_rows_out.append(
                    {
                        "suite": suite,
                        "frame_uid": frame_uid,
                        "episode_index": ep_idx,
                        "step_index": step_idx,
                        "instruction": payload["instruction"],
                        "token_index": int(tok),
                        "view_index": int(r["view_index"]),
                        "view": r["view"],
                        "token_in_view": int(r["token_in_view"]),
                        "oracle_mse": float(r["oracle_mse"]),
                        "self_action_score": float(r["self_action_score"]),
                        "expert_residual_score": float(r["expert_residual_score"]),
                        "fused_gradient_score": float(r["fused_gradient_score"]),
                        "ranker_prediction_score": float(r["ranker_prediction_score"]),
                        "directional_self_taylor": float(t_self[tok]),
                        "directional_res_taylor": float(t_res[tok]),
                        "directional_taylor_score": float(t_fused[tok]),
                    }
                )
            row_out = {
                "suite": suite,
                "frame_uid": frame_uid,
                "episode_index": ep_idx,
                "step_index": step_idx,
                "instruction": payload["instruction"],
                "num_candidates": int(cand.size),
                "z_norm_cv_candidates": coeff_var(z_norm[cand]),
                "z_norm_cv_all": coeff_var(z_norm),
                "rho_s_fused_t_fused": spearman_rho(s_fused[cand], t_fused[cand]),
                "rho_t_fused_oracle": spearman_rho(t_fused[cand], oracle),
            }
            rows_out.append(row_out)
            print(
                f"[{suite}] {frame_uid} cv={row_out['z_norm_cv_candidates']:.3f} "
                f"rho_s_t={row_out['rho_s_fused_t_fused']:.3f} "
                f"rho_t_oracle={row_out['rho_t_fused_oracle']:.3f}",
                flush=True,
            )

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with (out_dir / "taylor_chain_per_frame.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "suite",
            "frame_uid",
            "episode_index",
            "step_index",
            "instruction",
            "num_candidates",
            "z_norm_cv_candidates",
            "z_norm_cv_all",
            "rho_s_fused_t_fused",
            "rho_t_fused_oracle",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)
    with (out_dir / "directional_taylor_per_token.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "suite",
            "frame_uid",
            "episode_index",
            "step_index",
            "instruction",
            "token_index",
            "view_index",
            "view",
            "token_in_view",
            "oracle_mse",
            "self_action_score",
            "expert_residual_score",
            "fused_gradient_score",
            "ranker_prediction_score",
            "directional_self_taylor",
            "directional_res_taylor",
            "directional_taylor_score",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(token_rows_out)
    summarize(rows_out, out_dir)
    compute_directional_oir(token_rows_out, out_dir)


if __name__ == "__main__":
    main()
