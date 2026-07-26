#!/usr/bin/env python3
"""Small-scale Action-Causal Mass Adaptive Budgeting pre-experiment.

This script does not train any module.  It loads an existing Gate checkpoint,
scores cached OpenVLA-OFT visual tokens, calibrates causal-mass thresholds to
match target average keep ratios, and optionally runs a small real pruned
forward MSE/latency check against full OpenVLA-OFT actions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import random
import sys
import time
import types
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_pruning.common.gate import load_checkpoint
from causal_pruning.common.masks import (
    causal_mass_adaptive_mask,
    topk_mask,
)


def install_numpy_pickle_compat():
    core_mod = types.ModuleType("numpy._core")
    core_mod.__dict__.update(np.core.__dict__)
    core_mod.__path__ = []
    setattr(np, "_core", core_mod)
    sys.modules["numpy._core"] = core_mod
    sys.modules["numpy._core.numeric"] = np.core.numeric
    sys.modules["numpy._core.multiarray"] = np.core.multiarray
    if hasattr(np.core, "umath"):
        sys.modules["numpy._core.umath"] = np.core.umath


def parse_float_list(text: str) -> list[float]:
    return [float(x) for x in str(text).replace(";", ",").split(",") if x.strip()]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--gate_checkpoint", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20260702)
    p.add_argument("--samples_per_suite", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--target_keep_ratios", type=str, default="0.10,0.30,0.50,0.70")
    p.add_argument("--tau_grid", type=str, default="0.30,0.40,0.50,0.60,0.70,0.80,0.85,0.90,0.93,0.95,0.97,0.985,0.995")
    p.add_argument("--budget_mode", choices=["bucket", "continuous"], default="bucket")
    p.add_argument("--bucket_keep_ratios", type=str, default="0.05,0.10,0.15,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90")
    p.add_argument("--mass_mode", choices=["shift", "softmax", "relu"], default="shift")
    p.add_argument("--mass_temperature", type=float, default=1.0)
    p.add_argument("--run_action_mse", action="store_true")
    p.add_argument("--calibrated_thresholds_json", default="")
    p.add_argument("--label_dir", default="")
    p.add_argument(
        "--mse_records_json",
        default="",
        help="Optional lightweight JSON records with suite/episode_index/step_index for action MSE. "
        "When set, avoids loading full gradient label pickle files.",
    )
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--mse_states_per_suite", type=int, default=4)
    p.add_argument("--mse_tau_grid", type=str, default="0.50,0.70,0.85,0.93,0.97")
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--dtype", default="bf16")
    return p.parse_args()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({k for row in rows for k in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def load_index(cache_dir: Path) -> dict:
    return json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))


def load_shard(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def sample_cache_records(cache_dir: Path, samples_per_suite: int, seed: int) -> list[dict]:
    index = load_index(cache_dir)
    shards = index.get("shards", [])
    rng = random.Random(seed)
    by_suite_shard: dict[str, list[dict]] = defaultdict(list)
    for info in shards:
        # Keep this metadata-only pass cheap; index.json stores per-shard suite
        # in current generated caches.  If absent, we still inspect shard meta
        # lazily below.
        first_meta = info.get("first", {}) if isinstance(info.get("first", {}), dict) else {}
        suite = str(info.get("suite", first_meta.get("suite", "")))
        n = int(info.get("num_records", info.get("num_samples", info.get("n", 0))) or 0)
        if suite and n > 0:
            by_suite_shard[suite].append(info)
    if not by_suite_shard:
        by_suite: dict[str, list[tuple[dict, int]]] = defaultdict(list)
        for info in shards:
            shard = load_shard(cache_dir / "shards" / info["file"])
            metas = shard.get("meta", [{} for _ in range(int(shard["teacher"].shape[0]))])
            for i, meta in enumerate(metas):
                by_suite[str(meta.get("suite", "unknown"))].append((info, i))
        selected: list[dict] = []
        for suite, items in sorted(by_suite.items()):
            # Keep IO local: shuffle only inside the suite list, then stop as
            # soon as the target count is reached.
            rng.shuffle(items)
            for info, local_idx in items[: int(samples_per_suite)]:
                selected.append({"suite": suite, "shard": info["file"], "local_idx": int(local_idx)})
        rng.shuffle(selected)
        return selected

    selected: list[dict] = []
    for suite, infos in sorted(by_suite_shard.items()):
        remaining = int(samples_per_suite)
        # Read as few large shard files as possible.  Within each selected shard
        # choose evenly spaced local rows to cover different episodes/steps.
        for info in sorted(infos, key=lambda x: str(x.get("file", ""))):
            if remaining <= 0:
                break
            n = int(info.get("num_records", info.get("num_samples", info.get("n", 0))) or 0)
            if n <= 0:
                continue
            take = min(remaining, n)
            if take >= n:
                local_idxs = list(range(n))
            else:
                local_idxs = np.linspace(0, n - 1, num=take, dtype=np.int64).tolist()
            for local_idx in local_idxs:
                selected.append({"suite": suite, "shard": info["file"], "local_idx": int(local_idx)})
            remaining -= take
    rng.shuffle(selected)
    return selected


def gate_scores_for_samples(cache_dir: Path, gate_ckpt: str, selected: list[dict], device: str, batch_size: int) -> list[dict]:
    gate, _ = load_checkpoint(gate_ckpt, device=device)
    gate.eval()
    by_shard: dict[str, list[dict]] = defaultdict(list)
    for item in selected:
        by_shard[item["shard"]].append(item)

    rows: list[dict] = []
    with torch.no_grad():
        for shard_name, items in sorted(by_shard.items()):
            shard = load_shard(cache_dir / "shards" / shard_name)
            metas = shard.get("meta", [{} for _ in range(int(shard["teacher"].shape[0]))])
            local_idxs = [int(x["local_idx"]) for x in items]
            for start in range(0, len(local_idxs), int(batch_size)):
                idxs = local_idxs[start : start + int(batch_size)]
                idx = torch.as_tensor(idxs, dtype=torch.long)
                token_feat = shard["token_feat"][idx].to(device=device, dtype=torch.float32)
                pos = shard["pos"][idx].to(device=device, dtype=torch.float32)
                cam = shard["cam_id"][idx].to(device=device, dtype=torch.long)
                instr = shard["instr_embed"][idx].to(device=device, dtype=torch.float32)
                state = shard["state"][idx].to(device=device, dtype=torch.float32)
                logits = gate(token_feat, pos, cam, instr, state).detach().float().cpu().numpy()
                teacher = shard["teacher"][idx].detach().float().cpu().numpy()
                cam_np = shard["cam_id"][idx].detach().cpu().numpy()
                pos_np = shard["pos"][idx].detach().cpu().numpy()
                for j, li in enumerate(idxs):
                    meta = dict(metas[int(li)] or {})
                    rows.append(
                        {
                            "suite": str(meta.get("suite", items[start + j].get("suite", "unknown"))),
                            "episode_index": int(meta.get("episode_index", -1)),
                            "step_index": int(meta.get("step_index", meta.get("frame_index", -1))),
                            "sampling_reason": str(meta.get("sampling_reason", "")),
                            "scores": logits[j].astype(np.float32),
                            "teacher": teacher[j].astype(np.float32),
                            "cam_id": cam_np[j].astype(np.int64),
                            "pos": pos_np[j].astype(np.float32),
                        }
                    )
                del token_feat, pos, cam, instr, state, logits, teacher, cam_np, pos_np
            del shard
    return rows


def retained_mass(values: np.ndarray, mask: np.ndarray) -> float:
    x = np.nan_to_num(np.asarray(values, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    x = x - float(x.min())
    total = float(x.sum())
    return float(x[np.asarray(mask, dtype=bool)].sum() / total) if total > 1e-8 else float(np.asarray(mask).mean())


def evaluate_tau_grid(samples: list[dict], tau_grid: list[float], buckets: list[float], budget_mode: str, mass_mode: str, mass_temperature: float) -> list[dict]:
    rows: list[dict] = []
    for tau in tau_grid:
        keeps, teacher_masses, gate_masses = [], [], []
        bucket_counter: Counter[str] = Counter()
        for s in samples:
            mask, info = causal_mass_adaptive_mask(
                s["scores"],
                tau,
                s["cam_id"],
                mode=budget_mode,
                bucket_keep_ratios=buckets,
                mass_mode=mass_mode,
                mass_temperature=mass_temperature,
            )
            keeps.append(float(mask.mean()))
            teacher_masses.append(retained_mass(s["teacher"], mask))
            gate_masses.append(retained_mass(s["scores"], mask))
            for v in info.get("per_view", {}).values():
                bucket_counter[f"{float(v.get('bucket_keep_ratio', 0.0)):.3f}"] += 1
        rows.append(
            {
                "tau": float(tau),
                "actual_avg_keep": float(np.mean(keeps)),
                "actual_std_keep": float(np.std(keeps)),
                "actual_min_keep": float(np.min(keeps)),
                "actual_max_keep": float(np.max(keeps)),
                "teacher_mass_kept": float(np.mean(teacher_masses)),
                "gate_mass_kept": float(np.mean(gate_masses)),
                "num_samples": int(len(samples)),
                "bucket_usage": dict(bucket_counter),
            }
        )
    return rows


def calibrate_thresholds(tau_rows: list[dict], targets: list[float]) -> dict:
    out = {}
    for target in targets:
        best = min(tau_rows, key=lambda r: abs(float(r["actual_avg_keep"]) - float(target)))
        out[f"{target:.2f}"] = {
            "target_keep": float(target),
            "tau": float(best["tau"]),
            "actual_avg_keep": float(best["actual_avg_keep"]),
            "actual_std_keep": float(best["actual_std_keep"]),
            "teacher_mass_kept": float(best["teacher_mass_kept"]),
            "gate_mass_kept": float(best["gate_mass_kept"]),
        }
    return out


def fixed_vs_adaptive_proxy(samples: list[dict], calibrated: dict, buckets: list[float], budget_mode: str, mass_mode: str, mass_temperature: float) -> list[dict]:
    rows: list[dict] = []
    for key, cfg in calibrated.items():
        keep = float(cfg["target_keep"])
        tau = float(cfg["tau"])
        fixed_keeps, adapt_keeps = [], []
        fixed_teacher, adapt_teacher = [], []
        fixed_gate, adapt_gate = [], []
        adaptive_buckets: Counter[str] = Counter()
        for s in samples:
            fixed = topk_mask(s["scores"], keep, s["cam_id"], per_camera=True)
            adapt, info = causal_mass_adaptive_mask(
                s["scores"],
                tau,
                s["cam_id"],
                mode=budget_mode,
                bucket_keep_ratios=buckets,
                mass_mode=mass_mode,
                mass_temperature=mass_temperature,
            )
            fixed_keeps.append(float(fixed.mean()))
            adapt_keeps.append(float(adapt.mean()))
            fixed_teacher.append(retained_mass(s["teacher"], fixed))
            adapt_teacher.append(retained_mass(s["teacher"], adapt))
            fixed_gate.append(retained_mass(s["scores"], fixed))
            adapt_gate.append(retained_mass(s["scores"], adapt))
            for v in info.get("per_view", {}).values():
                adaptive_buckets[f"{float(v.get('bucket_keep_ratio', 0.0)):.3f}"] += 1
        rows.append(
            {
                "target_keep": keep,
                "fixed_avg_keep": float(np.mean(fixed_keeps)),
                "adaptive_avg_keep": float(np.mean(adapt_keeps)),
                "fixed_teacher_mass": float(np.mean(fixed_teacher)),
                "adaptive_teacher_mass": float(np.mean(adapt_teacher)),
                "delta_teacher_mass": float(np.mean(adapt_teacher) - np.mean(fixed_teacher)),
                "fixed_gate_mass": float(np.mean(fixed_gate)),
                "adaptive_gate_mass": float(np.mean(adapt_gate)),
                "delta_gate_mass": float(np.mean(adapt_gate) - np.mean(fixed_gate)),
                "adaptive_bucket_usage": dict(adaptive_buckets),
            }
        )
    return rows


def plot_tau_curves(tau_rows: list[dict], out_dir: Path) -> None:
    tau = [r["tau"] for r in tau_rows]
    keep = [r["actual_avg_keep"] for r in tau_rows]
    teacher = [r["teacher_mass_kept"] for r in tau_rows]
    fig, ax1 = plt.subplots(figsize=(7.2, 4.2), dpi=180)
    ax1.plot(tau, keep, marker="o", label="Actual AvgKeep")
    ax1.set_xlabel("Causal-mass threshold tau")
    ax1.set_ylabel("Actual average keep ratio")
    ax1.grid(True, alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(tau, teacher, marker="s", color="#df8f44", label="Teacher mass kept")
    ax2.set_ylabel("Retained V3Mix teacher mass")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "tau_vs_avgkeep_and_teacher_mass.png")
    plt.close(fig)


def plot_budget_distributions(samples: list[dict], calibrated: dict, buckets: list[float], budget_mode: str, mass_mode: str, mass_temperature: float, out_dir: Path) -> None:
    for key, cfg in calibrated.items():
        target = float(cfg["target_keep"])
        tau = float(cfg["tau"])
        keeps = []
        bucket_counts: Counter[str] = Counter()
        by_episode = defaultdict(list)
        for s in samples:
            mask, info = causal_mass_adaptive_mask(
                s["scores"],
                tau,
                s["cam_id"],
                mode=budget_mode,
                bucket_keep_ratios=buckets,
                mass_mode=mass_mode,
                mass_temperature=mass_temperature,
            )
            kr = float(mask.mean())
            keeps.append(kr)
            key_ep = (s["suite"], int(s["episode_index"]))
            if int(s["step_index"]) >= 0:
                by_episode[key_ep].append((int(s["step_index"]), kr))
            for v in info.get("per_view", {}).values():
                bucket_counts[f"{float(v.get('bucket_keep_ratio', 0.0)):.2f}"] += 1

        fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=180)
        ax.hist(keeps, bins=20, color="#9ecae1", edgecolor="white")
        ax.axvline(target, color="#222222", linestyle="--", linewidth=1.2, label=f"target {target:.2f}")
        ax.set_xlabel("Per-frame keep ratio")
        ax.set_ylabel("Frames")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"keep_ratio_hist_target_{target:.2f}.png")
        plt.close(fig)

        labels = sorted(bucket_counts.keys(), key=lambda x: float(x))
        vals = [bucket_counts[k] for k in labels]
        fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=180)
        ax.bar(labels, vals, color="#b7e4c7", edgecolor="white")
        ax.set_xlabel("Per-view budget bucket")
        ax.set_ylabel("Usage count")
        fig.tight_layout()
        fig.savefig(out_dir / f"bucket_usage_target_{target:.2f}.png")
        plt.close(fig)

        if by_episode:
            ep, seq = max(by_episode.items(), key=lambda kv: len(kv[1]))
            seq = sorted(seq)
            fig, ax = plt.subplots(figsize=(7.0, 3.6), dpi=180)
            ax.plot([x[0] for x in seq], [x[1] for x in seq], marker="o", linewidth=1.4)
            ax.axhline(target, color="#222222", linestyle="--", linewidth=1.0)
            ax.set_xlabel("Rollout step")
            ax.set_ylabel("Adaptive keep ratio")
            ax.set_title(f"{ep[0]} episode {ep[1]} target {target:.2f}")
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            fig.savefig(out_dir / f"rollout_keep_curve_target_{target:.2f}.png")
            plt.close(fig)


def load_pickle(path: Path):
    install_numpy_pickle_compat()
    with path.open("rb") as f:
        return pickle.load(f)


def mse_action_eval(args, calibrated: dict, buckets: list[float], out_dir: Path) -> list[dict]:
    if not args.run_action_mse:
        return []
    from causal_pruning.common.gate import make_gate_metadata
    from causal_pruning.common.openvla_pruning_model import OpenVLAPruningModel, checkpoint_for_suite
    from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes
    from causal_pruning.common.masks import mse

    mse_records_by_suite: dict[str, list[dict]] = defaultdict(list)
    if args.mse_records_json:
        raw_records = json.loads(Path(args.mse_records_json).read_text(encoding="utf-8"))
        if isinstance(raw_records, dict):
            raw_records = raw_records.get("records", raw_records.get("samples", []))
        for rec in raw_records:
            suite = str(rec.get("suite", ""))
            if suite:
                mse_records_by_suite[suite].append(rec)
        for suite in list(mse_records_by_suite.keys()):
            # Stable stage/rollout order keeps the small MSE subset reproducible.
            mse_records_by_suite[suite] = sorted(
                mse_records_by_suite[suite],
                key=lambda r: (
                    int(r.get("episode_index", -1)),
                    int(r.get("step_index", r.get("frame_index", -1))),
                ),
            )
    elif not args.label_dir:
        raise ValueError("--label_dir is required for --run_action_mse")
    gate, _ = load_checkpoint(args.gate_checkpoint, device=args.device)
    gate.eval()
    rows: list[dict] = []
    for suite in args.suites:
        if mse_records_by_suite:
            records = mse_records_by_suite.get(suite, [])[: max(1, int(args.mse_states_per_suite))]
            if not records:
                raise ValueError(f"No MSE records found for suite={suite} in {args.mse_records_json}")
        else:
            records = load_pickle(Path(args.label_dir) / f"gradient_labels_{suite}.pkl")
            records = records[: max(1, int(args.mse_states_per_suite))]
        by_episode = defaultdict(list)
        for state_idx, rec in enumerate(records):
            by_episode[int(rec["episode_index"])].append((state_idx, rec))
        for recs in by_episode.values():
            recs.sort(key=lambda x: int(x[1]["step_index"]))
        model = OpenVLAPruningModel(
            checkpoint_for_suite(suite, args.pretrained_checkpoint),
            suite=suite,
            device=args.device,
            dtype=args.dtype,
        )
        _, _, ds = iter_rlds_episodes(args.data_dir, suite)
        done = 0
        for ep_idx, episode in enumerate(ds):
            recs = by_episode.get(int(ep_idx))
            if not recs:
                continue
            steps = list(episode["steps"])
            for state_idx, rec in recs:
                payload = extract_step_payload(steps[int(rec["step_index"])])
                prep = model.prepare(payload["images"], payload["instruction"], payload["state"])
                full_mask = np.ones(prep.n_vis, dtype=bool)
                full_action, full_s, _ = model.run_pruned(prep, full_mask)
                pos, cam = make_gate_metadata(prep.n_vis, model.num_images, prep.projected_vision.device)
                with torch.no_grad():
                    logits = gate(
                        prep.projected_vision[:, : prep.n_vis],
                        pos.unsqueeze(0),
                        cam.unsqueeze(0),
                        prep.instr_embed,
                        torch.tensor(prep.proprio, device=prep.projected_vision.device).reshape(1, -1)
                        if prep.proprio is not None
                        else None,
                    )
                scores = logits.detach().float().cpu().numpy()[0]
                cam_np = cam.detach().cpu().numpy()
                for key, cfg in calibrated.items():
                    keep = float(cfg["target_keep"])
                    tau = float(cfg["tau"])
                    for method in ("fixed_topk", "causal_mass_adaptive"):
                        t0 = time.perf_counter()
                        if method == "fixed_topk":
                            mask = topk_mask(scores, keep, cam_np, per_camera=True)
                            info = {}
                        else:
                            mask, info = causal_mass_adaptive_mask(
                                scores,
                                tau,
                                cam_np,
                                mode=args.budget_mode,
                                bucket_keep_ratios=buckets,
                                mass_mode=args.mass_mode,
                                mass_temperature=float(args.mass_temperature),
                            )
                        selection_s = time.perf_counter() - t0
                        pred, pruned_s, kept = model.run_pruned(prep, mask)
                        rows.append(
                            {
                                "suite": suite,
                                "state_index": int(state_idx),
                                "episode_index": int(rec["episode_index"]),
                                "step_index": int(rec["step_index"]),
                                "method": method,
                                "target_keep": keep,
                                "tau": tau if method == "causal_mass_adaptive" else "",
                                "mse": mse(pred, full_action),
                                "full_forward_s": float(full_s),
                                "pruned_forward_s": float(pruned_s),
                                "selection_s": float(selection_s),
                                "kept_tokens": int(kept),
                                "actual_keep": float(kept / max(1, prep.n_vis)),
                                "budget_info": json.dumps(info, ensure_ascii=False),
                            }
                        )
                done += 1
                if done >= int(args.mse_states_per_suite):
                    break
            if done >= int(args.mse_states_per_suite):
                break
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_csv(out_dir / "action_mse_details.csv", rows)
    return rows


def summarize_mse(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["method"], float(r["target_keep"]))].append(r)
    out = []
    for (method, keep), vals in sorted(grouped.items()):
        out.append(
            {
                "method": method,
                "target_keep": keep,
                "n": len(vals),
                "actual_keep": float(np.mean([float(v["actual_keep"]) for v in vals])),
                "mse": float(np.mean([float(v["mse"]) for v in vals])),
                "pruned_forward_s": float(np.mean([float(v["pruned_forward_s"]) for v in vals])),
                "selection_s": float(np.mean([float(v["selection_s"]) for v in vals])),
            }
        )
    return out


def plot_mse_summary(summary_rows: list[dict], out_dir: Path) -> None:
    if not summary_rows:
        return
    keeps = sorted({float(r["target_keep"]) for r in summary_rows})
    methods = sorted({str(r["method"]) for r in summary_rows})
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=180)
    for m in methods:
        vals = []
        for k in keeps:
            row = next((r for r in summary_rows if r["method"] == m and abs(float(r["target_keep"]) - k) < 1e-9), None)
            vals.append(float(row["mse"]) if row else np.nan)
        ax.plot(keeps, vals, marker="o", label=m)
    ax.set_xlabel("Target average keep ratio")
    ax.set_ylabel("Offline action MSE vs full")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fixed_vs_adaptive_action_mse.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=180)
    for m in methods:
        vals = []
        for k in keeps:
            row = next((r for r in summary_rows if r["method"] == m and abs(float(r["target_keep"]) - k) < 1e-9), None)
            vals.append(float(row["pruned_forward_s"]) * 1000.0 if row else np.nan)
        ax.plot(keeps, vals, marker="o", label=m)
    ax.set_xlabel("Target average keep ratio")
    ax.set_ylabel("Pruned forward latency (ms)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fixed_vs_adaptive_latency.png")
    plt.close(fig)


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = parse_float_list(args.target_keep_ratios)
    tau_grid = parse_float_list(args.tau_grid)
    buckets = parse_float_list(args.bucket_keep_ratios)
    write_json(out_dir / "config.json", vars(args))

    samples = []
    tau_rows = []
    proxy_rows = []
    if args.calibrated_thresholds_json:
        calibrated = json.loads(Path(args.calibrated_thresholds_json).read_text(encoding="utf-8"))
        write_json(out_dir / "calibrated_thresholds.json", calibrated)
    else:
        selected = sample_cache_records(Path(args.cache_dir), args.samples_per_suite, args.seed)
        write_json(out_dir / "sample_manifest.json", selected)
        samples = gate_scores_for_samples(Path(args.cache_dir), args.gate_checkpoint, selected, args.device, args.batch_size)
        compact_samples = [
            {k: v for k, v in s.items() if k not in {"scores", "teacher", "cam_id", "pos"}}
            for s in samples
        ]
        write_json(out_dir / "sample_metadata.json", compact_samples)

        tau_rows = evaluate_tau_grid(samples, tau_grid, buckets, args.budget_mode, args.mass_mode, args.mass_temperature)
        write_csv(out_dir / "tau_vs_avgkeep.csv", [{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in tau_rows])
        calibrated = calibrate_thresholds(tau_rows, targets)
        write_json(out_dir / "calibrated_thresholds.json", calibrated)
        proxy_rows = fixed_vs_adaptive_proxy(samples, calibrated, buckets, args.budget_mode, args.mass_mode, args.mass_temperature)
        write_csv(out_dir / "fixed_vs_adaptive_proxy.csv", [{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in proxy_rows])
        plot_tau_curves(tau_rows, out_dir)
        plot_budget_distributions(samples, calibrated, buckets, args.budget_mode, args.mass_mode, args.mass_temperature, out_dir)

    mse_rows = mse_action_eval(args, calibrated, buckets, out_dir)
    mse_summary = summarize_mse(mse_rows)
    write_csv(out_dir / "fixed_vs_adaptive_action_mse_summary.csv", mse_summary)
    plot_mse_summary(mse_summary, out_dir)
    write_json(
        out_dir / "summary.json",
        {
            "num_samples": len(samples),
            "calibrated_thresholds": calibrated,
            "proxy_comparison": proxy_rows,
            "action_mse_summary": mse_summary,
        },
    )
    print(f"PASS: Action-Causal Mass Adaptive Budgeting pre-experiment completed: {out_dir}")


if __name__ == "__main__":
    main()
