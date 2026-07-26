#!/usr/bin/env python3
"""Small OpenVLA-OFT oracle-vs-score Spearman check on LIBERO-RIDS.

This script samples a small number of frames per LIBERO suite, physically
deletes randomly selected visual tokens one at a time, and compares several
importance scores against the resulting action-chunk MSE oracle.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch


SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def add_openvla_root(root: str) -> None:
    root_path = Path(root).resolve()
    if str(root_path) not in sys.path:
        sys.path.insert(0, str(root_path))


def rankdata_average(x: Sequence[float]) -> np.ndarray:
    """Average-rank transform with rank 1 assigned to the smallest value."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    i = 0
    while i < x.size:
        j = i + 1
        while j < x.size and x[order[j]] == x[order[i]]:
            j += 1
        avg = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg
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
    # rankdata_average returns [1, N]; convert to [0, 1].
    return ((rankdata_average(x) - 1.0) / max(1, x.size - 1)).astype(np.float32)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=SUITES, default=None)
    p.add_argument("--openvla_root", default=".")
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--gate_checkpoint", required=True)
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--frames_per_suite", type=int, default=5)
    p.add_argument("--tokens_per_view", type=int, default=32)
    p.add_argument("--seed", type=int, default=20260723)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--expert_norm_mode", choices=["q99", "bounds"], default="q99")
    p.add_argument("--no_ranker", action="store_true")
    p.add_argument("--oir_keep_ratios", default="0.10,0.20,0.30,0.50,0.70")
    p.add_argument("--merge", action="store_true")
    return p.parse_args()


def collect_episode_lengths(data_dir: str, suite: str) -> List[int]:
    from causal_pruning.common.rlds_utils import iter_rlds_episodes

    _, _, ds = iter_rlds_episodes(data_dir, suite)
    lengths = []
    for ep in ds:
        lengths.append(len(list(ep["steps"])))
    return lengths


def uniform_global_targets(lengths: Sequence[int], n: int) -> List[Tuple[int, int]]:
    total = int(sum(lengths))
    if total <= 0:
        return []
    globals_ = np.linspace(0, total - 1, n).round().astype(np.int64)
    targets = []
    cum = np.cumsum([0] + list(lengths))
    for g in globals_:
        ep_idx = int(np.searchsorted(cum[1:], int(g), side="right"))
        local = int(g - cum[ep_idx])
        local = max(0, min(local, int(lengths[ep_idx]) - 1))
        targets.append((ep_idx, local))
    return targets


def load_payloads(data_dir: str, suite: str, targets: Sequence[Tuple[int, int]]):
    from causal_pruning.common.rlds_utils import extract_step_payload

    target_by_ep: Dict[int, List[int]] = {}
    for ep_idx, step_idx in targets:
        target_by_ep.setdefault(int(ep_idx), []).append(int(step_idx))
    payloads = []
    _, _, ds = __import__("causal_pruning.common.rlds_utils", fromlist=["iter_rlds_episodes"]).iter_rlds_episodes(data_dir, suite)
    for ep_idx, ep in enumerate(ds):
        if ep_idx not in target_by_ep:
            continue
        steps = list(ep["steps"])
        for step_idx in sorted(target_by_ep[ep_idx]):
            payload = extract_step_payload(steps[step_idx])
            if payload is None:
                continue
            payloads.append((ep_idx, step_idx, steps, payload))
        if len(payloads) >= len(targets):
            break
    return payloads


def candidate_tokens(n_vis: int, num_images: int, tokens_per_view: int, rng: np.random.Generator) -> np.ndarray:
    if num_images <= 0 or n_vis % num_images != 0:
        raise ValueError(f"Expected divisible visual tokens, got n_vis={n_vis}, num_images={num_images}")
    per = n_vis // num_images
    if num_images < 2:
        raise ValueError("This check expects global and wrist views.")
    picks: List[np.ndarray] = []
    for view in [0, 1]:
        start = view * per
        end = start + per
        picks.append(rng.choice(np.arange(start, end), size=min(tokens_per_view, per), replace=False))
    return np.sort(np.concatenate(picks).astype(np.int64))


def run_suite(args: argparse.Namespace) -> None:
    add_openvla_root(args.openvla_root)
    from causal_pruning.common.gate import load_checkpoint, make_gate_metadata
    from causal_pruning.common.openvla_pruning_model import OpenVLAPruningModel, checkpoint_for_suite
    from causal_pruning.common.rlds_utils import expert_action_chunk

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(args.seed) + 97 * SUITES.index(args.suite))

    print(f"[{args.suite}] collecting episode lengths", flush=True)
    lengths = collect_episode_lengths(args.data_dir, args.suite)
    targets = uniform_global_targets(lengths, args.frames_per_suite)
    print(f"[{args.suite}] targets={targets}", flush=True)
    payloads = load_payloads(args.data_dir, args.suite, targets)

    gate = None
    if not args.no_ranker:
        gate, _ = load_checkpoint(args.gate_checkpoint, device=args.device)
        gate.eval()

    model = OpenVLAPruningModel(
        checkpoint_for_suite(args.suite, args.pretrained_checkpoint),
        suite=args.suite,
        device=args.device,
        dtype=args.dtype,
    )
    action_stats = model.vla.norm_stats[model.cfg.unnorm_key]["action"]

    rows = []
    token_rows = []
    details_path = out_dir / f"per_frame_{args.suite}.jsonl"
    csv_path = out_dir / f"per_frame_{args.suite}.csv"
    token_csv_path = out_dir / f"oracle_alignment_per_token_{args.suite}.csv"
    with details_path.open("w", encoding="utf-8") as jf:
        for local_i, (ep_idx, step_idx, steps, payload) in enumerate(payloads):
            t0 = time.time()
            expert = expert_action_chunk(
                steps,
                step_idx,
                model.chunk_len,
                action_stats,
                mode=args.expert_norm_mode,
            )
            self_out = model.gradient_scores(
                payload["images"],
                payload["instruction"],
                payload["state"],
                objective="self_l2_sum",
                compute_attention=False,
            )
            residual_out = model.gradient_scores(
                payload["images"],
                payload["instruction"],
                payload["state"],
                objective="expert_residual_l2_sum",
                expert_action_norm=expert["expert_action_norm"],
                expert_valid_mask=expert["expert_action_valid_mask"],
                compute_attention=False,
            )

            prep = model.prepare(payload["images"], payload["instruction"], payload["state"])
            full_action = self_out["normalized_action"]
            n_vis = int(prep.n_vis)
            cand = candidate_tokens(n_vis, model.num_images, args.tokens_per_view, rng)

            oracle = []
            for tok in cand.tolist():
                mask = np.ones(n_vis, dtype=bool)
                mask[int(tok)] = False
                pred, _, _ = model.run_pruned(prep, mask)
                oracle.append(float(np.mean((pred - full_action) ** 2)))
            oracle = np.asarray(oracle, dtype=np.float64)

            self_scores = rank_norm(np.asarray(self_out["causal_scores"], dtype=np.float32))
            residual_scores = rank_norm(np.asarray(residual_out["causal_scores"], dtype=np.float32))
            fused_scores = self_scores + residual_scores

            ranker_scores = np.full((n_vis,), np.nan, dtype=np.float32)
            if gate is not None:
                pos, cam = make_gate_metadata(n_vis, model.num_images, prep.projected_vision.device)
                state = torch.tensor(
                    prep.proprio if prep.proprio is not None else payload["state"],
                    dtype=torch.float32,
                    device=prep.projected_vision.device,
                ).reshape(1, -1)[:, :8]
                with torch.no_grad():
                    logits = gate(
                        prep.projected_vision[:, :n_vis, :],
                        pos.unsqueeze(0),
                        cam.unsqueeze(0),
                        prep.instr_embed,
                        state,
                )
                ranker_scores = logits.detach().float().cpu().numpy()[0]

            per_view = n_vis // model.num_images
            for tok, oracle_mse in zip(cand.astype(int).tolist(), oracle.astype(float).tolist()):
                view_idx = int(tok // per_view)
                token_rows.append(
                    {
                        "suite": args.suite,
                        "frame_uid": f"{args.suite}_{local_i}",
                        "frame_id": int(local_i),
                        "episode_index": int(ep_idx),
                        "step_index": int(step_idx),
                        "instruction": payload["instruction"],
                        "token_index": int(tok),
                        "view_index": view_idx,
                        "view": "global" if view_idx == 0 else "wrist" if view_idx == 1 else f"view_{view_idx}",
                        "token_in_view": int(tok % per_view),
                        "oracle_mse": float(oracle_mse),
                        "self_action_score": float(self_scores[tok]),
                        "expert_residual_score": float(residual_scores[tok]),
                        "fused_gradient_score": float(fused_scores[tok]),
                        "ranker_prediction_score": float(ranker_scores[tok]),
                    }
                )

            result = {
                "suite": args.suite,
                "frame_id": int(local_i),
                "episode_index": int(ep_idx),
                "step_index": int(step_idx),
                "instruction": payload["instruction"],
                "num_candidates": int(cand.size),
                "rho_self_action": spearman_rho(oracle, self_scores[cand]),
                "rho_expert_residual": spearman_rho(oracle, residual_scores[cand]),
                "rho_fused_gradient": spearman_rho(oracle, fused_scores[cand]),
                "rho_ranker_prediction": spearman_rho(oracle, ranker_scores[cand]),
                "oracle_mean": float(np.mean(oracle)),
                "oracle_std": float(np.std(oracle)),
                "elapsed_s": float(time.time() - t0),
                "candidate_tokens": cand.astype(int).tolist(),
            }
            rows.append(result)
            jf.write(json.dumps(result, ensure_ascii=False) + "\n")
            jf.flush()
            print(
                f"[{args.suite}] frame {local_i + 1}/{len(payloads)} "
                f"ep={ep_idx} step={step_idx} "
                f"rho self={result['rho_self_action']:.3f} "
                f"res={result['rho_expert_residual']:.3f} "
                f"fused={result['rho_fused_gradient']:.3f} "
                f"ranker={result['rho_ranker_prediction']:.3f} "
                f"elapsed={result['elapsed_s']:.1f}s",
                flush=True,
            )

    fieldnames = [
        "suite",
        "frame_id",
        "episode_index",
        "step_index",
        "instruction",
        "num_candidates",
        "rho_self_action",
        "rho_expert_residual",
        "rho_fused_gradient",
        "rho_ranker_prediction",
        "oracle_mean",
        "oracle_std",
        "elapsed_s",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})
    token_fieldnames = [
        "suite",
        "frame_uid",
        "frame_id",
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
    ]
    with token_csv_path.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=token_fieldnames)
        writer.writeheader()
        writer.writerows(token_rows)
    print(f"[{args.suite}] wrote {csv_path}", flush=True)
    print(f"[{args.suite}] wrote {token_csv_path}", flush=True)


def parse_keep_ratios(s: str) -> List[float]:
    ratios = []
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        ratio = float(item)
        if not 0.0 < ratio <= 1.0:
            raise ValueError(f"Invalid keep ratio: {ratio}")
        ratios.append(ratio)
    if not ratios:
        raise ValueError("At least one OIR keep ratio is required")
    return ratios


def compute_oir_summary(token_rows: List[Dict[str, str]], keep_ratios: Sequence[float], out_dir: Path) -> None:
    by_frame: Dict[str, List[Dict[str, str]]] = {}
    for row in token_rows:
        by_frame.setdefault(row["frame_uid"], []).append(row)

    score_keys = [
        ("Fused Label", "fused_gradient_score"),
        ("Ranker", "ranker_prediction_score"),
    ]
    oir_rows = []
    for frame_uid, rows in sorted(by_frame.items()):
        oracle = np.asarray([float(r["oracle_mse"]) for r in rows], dtype=np.float64)
        if oracle.size == 0:
            continue
        for keep_ratio in keep_ratios:
            k = max(1, min(int(round(oracle.size * float(keep_ratio))), oracle.size))
            oracle_order = np.argsort(-oracle, kind="mergesort")[:k]
            denom = float(np.sum(oracle[oracle_order]))
            for method_name, score_key in score_keys:
                scores = np.asarray([float(r[score_key]) for r in rows], dtype=np.float64)
                method_order = np.argsort(-scores, kind="mergesort")[:k]
                numer = float(np.sum(oracle[method_order]))
                ref = rows[0]
                oir_rows.append(
                    {
                        "suite": ref["suite"],
                        "frame_uid": frame_uid,
                        "frame_id": ref["frame_id"],
                        "episode_index": ref["episode_index"],
                        "step_index": ref["step_index"],
                        "method": method_name,
                        "keep_ratio": float(keep_ratio),
                        "k": int(k),
                        "oracle_topk_sum": denom,
                        "method_topk_oracle_sum": numer,
                        "oir": float(numer / denom) if denom > 0 else float("nan"),
                    }
                )

    with (out_dir / "oir_per_frame.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "suite",
            "frame_uid",
            "frame_id",
            "episode_index",
            "step_index",
            "method",
            "keep_ratio",
            "k",
            "oracle_topk_sum",
            "method_topk_oracle_sum",
            "oir",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(oir_rows)

    summary_rows = []
    for method_name, _ in score_keys:
        for keep_ratio in keep_ratios:
            vals = np.asarray(
                [
                    float(r["oir"])
                    for r in oir_rows
                    if r["method"] == method_name and abs(float(r["keep_ratio"]) - float(keep_ratio)) < 1e-9
                ],
                dtype=np.float64,
            )
            vals = vals[np.isfinite(vals)]
            summary_rows.append(
                {
                    "method": method_name,
                    "keep_ratio": float(keep_ratio),
                    "n": int(vals.size),
                    "oir_mean": float(np.mean(vals)) if vals.size else float("nan"),
                    "oir_se": float(np.std(vals, ddof=1) / math.sqrt(vals.size)) if vals.size > 1 else 0.0,
                }
            )

    with (out_dir / "oir_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "keep_ratio", "n", "oir_mean", "oir_se"])
        writer.writeheader()
        writer.writerows(summary_rows)
    (out_dir / "oir_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")

    lines = ["| Method | Keep Ratio | OIR@K (mean +/- SE) |", "|---|---:|---:|"]
    for r in summary_rows:
        lines.append(f"| {r['method']} | {r['keep_ratio']:.2f} | {r['oir_mean']:.3f} +/- {r['oir_se']:.3f} |")
    (out_dir / "oir_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update(
            {
                "font.family": "serif",
                "font.size": 16,
                "axes.labelsize": 18,
                "legend.fontsize": 14,
                "xtick.labelsize": 15,
                "ytick.labelsize": 15,
            }
        )
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        colors = {"Fused Label": "#86bd84", "Ranker": "#9ecae1"}
        markers = {"Fused Label": "D", "Ranker": "o"}
        for method_name, _ in score_keys:
            xs, ys, es = [], [], []
            for r in summary_rows:
                if r["method"] == method_name:
                    xs.append(float(r["keep_ratio"]) * 100.0)
                    ys.append(float(r["oir_mean"]))
                    es.append(float(r["oir_se"]))
            ax.errorbar(
                xs,
                ys,
                yerr=es,
                marker=markers[method_name],
                linewidth=2.8,
                markersize=7,
                capsize=3,
                color=colors[method_name],
                label=method_name,
            )
        ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.5, label="Oracle")
        ax.set_xlabel("Retained token ratio (%)")
        ax.set_ylabel("OIR@K")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.45)
        ax.legend(frameon=True, loc="lower right")
        fig.tight_layout()
        fig.savefig(out_dir / "oir_curve.png", dpi=300)
        fig.savefig(out_dir / "oir_curve.pdf")
        plt.close(fig)
    except Exception as exc:
        (out_dir / "oir_plot_error.txt").write_text(str(exc), encoding="utf-8")


def merge_results(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    all_rows = []
    token_rows = []
    for suite in SUITES:
        p = out_dir / f"per_frame_{suite}.csv"
        if not p.exists():
            continue
        with p.open("r", newline="", encoding="utf-8") as f:
            all_rows.extend(list(csv.DictReader(f)))
        tp = out_dir / f"oracle_alignment_per_token_{suite}.csv"
        if tp.exists():
            with tp.open("r", newline="", encoding="utf-8") as f:
                token_rows.extend(list(csv.DictReader(f)))
    if not all_rows:
        raise FileNotFoundError(f"No per-frame CSVs found in {out_dir}")

    metrics = [
        ("Self-Action", "rho_self_action"),
        ("Expert-Residual", "rho_expert_residual"),
        ("Fused Gradient Label", "rho_fused_gradient"),
        ("Ranker Prediction", "rho_ranker_prediction"),
    ]
    summary = []
    for name, key in metrics:
        vals = np.asarray([float(r[key]) for r in all_rows if r.get(key, "") not in {"", "nan", "NaN"}], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        mean = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / math.sqrt(vals.size)) if vals.size > 1 else 0.0
        summary.append({"score": name, "n": int(vals.size), "spearman_mean": mean, "spearman_se": se})

    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["score", "n", "spearman_mean", "spearman_se"])
        writer.writeheader()
        writer.writerows(summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "| Score | Spearman ρ (mean ± SE) |",
        "|---|---:|",
    ]
    for r in summary:
        lines.append(f"| {r['score']} | {r['spearman_mean']:.3f} ± {r['spearman_se']:.3f} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)

    if token_rows:
        token_path = out_dir / "oracle_alignment_per_token.csv"
        with token_path.open("w", newline="", encoding="utf-8") as f:
            fieldnames = list(token_rows[0].keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(token_rows)
        compute_oir_summary(token_rows, parse_keep_ratios(args.oir_keep_ratios), out_dir)
        print(f"Wrote {token_path}", flush=True)


def main() -> None:
    args = parse_args()
    if args.merge:
        merge_results(args)
    else:
        if args.suite is None:
            raise ValueError("--suite is required unless --merge is set")
        run_suite(args)


if __name__ == "__main__":
    main()
