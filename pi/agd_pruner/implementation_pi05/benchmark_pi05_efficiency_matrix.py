#!/usr/bin/env python3
"""Batch PI0.5 pruning latency/FLOPs benchmark on RLDS observations.

This is a lightweight companion to ``benchmark_true_prefix_latency.py``.  It
loads the PI0.5 checkpoint once, then re-wraps the base policy for several
prune rates/methods so a small efficiency table can be produced quickly on one
GPU.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np

from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config

from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs
from code_for_analysis.pi05_pruning.policy import Pi05PruningPolicy
from code_for_analysis.pi05_pruning.schema import Method, SelectorConfig


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", required=True)
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--model_config", default="pi05_libero", choices=("pi0_libero", "pi05_libero"))
    p.add_argument("--suites", default=",".join(SUITES))
    p.add_argument("--methods", default="ours_v3mix_guarded")
    p.add_argument("--prune_rates", default="0.3,0.5,0.7,0.9")
    p.add_argument("--gate_checkpoint", default="")
    p.add_argument("--risk_checkpoint", default="")
    p.add_argument("--selector_device", default="cuda")
    p.add_argument("--num_steps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=20260712)
    p.add_argument("--base_budget_policy", default="per_view_adaptive", choices=("per_view_adaptive", "global_topk"))
    p.add_argument("--wrist_budget_weight", type=float, default=1.35)
    p.add_argument("--semantic_anchor_ratio", type=float, default=0.0)
    p.add_argument("--lambda_redundancy", type=float, default=0.04)
    p.add_argument("--view_min_budget_share", type=float, default=0.40)
    p.add_argument("--view_max_budget_share", type=float, default=0.60)
    return p.parse_args()


def one_payload(suite: str) -> dict[str, Any]:
    _, _, dataset = iter_rlds_episodes("data/modified_libero_rlds", suite)
    for episode in dataset:
        for step in episode["steps"]:
            payload = extract_step_payload(step)
            if payload is not None:
                return payload
    raise RuntimeError(f"No valid RLDS step found for {suite}")


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) >= 5:
        values = sorted(float(v) for v in values)[1:-1]
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.mean(values)), float(statistics.pstdev(values))


def get_llm_dims(model) -> dict[str, int]:
    cfg = model.PaliGemma.llm.module.configs[0]
    depth = int(getattr(cfg, "depth"))
    width = int(getattr(cfg, "width", getattr(cfg, "embed_dim", 0)))
    mlp_dim = int(getattr(cfg, "mlp_dim", getattr(cfg, "hidden_dim", 0)))
    if mlp_dim <= 0:
        # Gemma commonly uses an 8/3-ish expansion; this branch is only a
        # fallback for config variants that hide the intermediate dimension.
        mlp_dim = int(round(width * 8 / 3))
    return {"layers": depth, "hidden_size": width, "ffn_size": mlp_dim}


def prefill_layer_flops(n: float, d: float, m: float) -> float:
    return 4.0 * n * d * d + 2.0 * n * n * d + 2.0 * n * d * m


def suffix_layer_flops(q: float, kv: float, d: float, m: float) -> float:
    # Cached-prefix action denoising: only q suffix tokens are projected, while
    # attention reads kv prefix+suffix keys/values.
    return 4.0 * q * d * d + 2.0 * q * kv * d + 2.0 * q * d * m


def estimate_rollout_flops_t(prefix_len: int, suffix_len: int, dims: dict[str, int], num_steps: int) -> float:
    layers = float(dims["layers"])
    d = float(dims["hidden_size"])
    m = float(dims["ffn_size"])
    prefix = prefill_layer_flops(float(prefix_len), d, m)
    suffix = suffix_layer_flops(float(suffix_len), float(prefix_len + suffix_len), d, m)
    return layers * (prefix + float(num_steps) * suffix) / 1e12


def build_wrapper(base_policy, args: argparse.Namespace, method: Method, prune_rate: float) -> Pi05PruningPolicy:
    extra = {
        "base_budget_policy": args.base_budget_policy,
        "wrist_budget_weight": args.wrist_budget_weight,
    }
    cfg = SelectorConfig(
        method=method,
        prune_rate=float(prune_rate),
        gate_checkpoint=Path(args.gate_checkpoint) if args.gate_checkpoint else None,
        risk_checkpoint=Path(args.risk_checkpoint) if args.risk_checkpoint else None,
        view_min_budget_share=float(args.view_min_budget_share),
        view_max_budget_share=float(args.view_max_budget_share),
        semantic_anchor_ratio=float(args.semantic_anchor_ratio),
        lambda_redundancy=float(args.lambda_redundancy),
        enable_guard=method.value in {"ours_v3mix_guarded", "ours_v3mix_risk"},
        enable_risk=method.value == "ours_v3mix_risk",
        extra=extra,
    )
    return Pi05PruningPolicy(base_policy, cfg, selector_device=args.selector_device, num_steps=args.num_steps)


def run_policy(policy: Pi05PruningPolicy, raw_obs: dict[str, Any], repeats: int, seed: int) -> dict[str, Any]:
    model = policy._base._model
    rng = jax.random.key(seed)
    noise = np.asarray(jax.random.normal(rng, (model.action_horizon, model.action_dim)), dtype=np.float32)
    infer_ms: list[float] = []
    wall_ms: list[float] = []
    selector_ms: list[float] = []
    infos: list[dict[str, Any]] = []
    for i in range(repeats):
        t0 = time.perf_counter()
        out = policy.infer(raw_obs, noise=noise)
        wall_ms.append((time.perf_counter() - t0) * 1000.0)
        infer_ms.append(float(out.get("policy_timing", {}).get("infer_ms", 0.0)))
        info = out.get("pruning_info", {}) or {}
        infos.append(info)
        selector_ms.append(float(info.get("selector_overhead_ms", 0.0)))
        noise = np.asarray(jax.random.normal(jax.random.fold_in(rng, i + 1), (model.action_horizon, model.action_dim)), dtype=np.float32)
    infer_mean, infer_std = mean_std(infer_ms)
    wall_mean, wall_std = mean_std(wall_ms)
    selector_mean, selector_std = mean_std(selector_ms)
    info = infos[-1] if infos else {}
    return {
        "infer_ms_mean": infer_mean,
        "infer_ms_std": infer_std,
        "wall_ms_mean": wall_mean,
        "wall_ms_std": wall_std,
        "selector_overhead_ms_mean": selector_mean,
        "selector_overhead_ms_std": selector_std,
        "pruning_info": sanitize(info),
    }


def sanitize(x):
    if isinstance(x, dict):
        return {str(k): sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    if isinstance(x, np.ndarray):
        if x.size > 32:
            return {"shape": list(x.shape), "dtype": str(x.dtype)}
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, Path):
        return str(x)
    return x


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    methods = [Method(m.strip()) for m in args.methods.split(",") if m.strip()]
    prune_rates = [float(x) for x in args.prune_rates.split(",") if x.strip()]

    cfg = _config.get_config(args.model_config)
    base_policy = _policy_config.create_trained_policy(cfg, args.checkpoint)
    dims = get_llm_dims(base_policy._model)
    suffix_len = int(base_policy._model.action_horizon)

    raw_by_suite = {suite: raw_to_policy_obs(one_payload(suite)) for suite in suites}
    rows: list[dict[str, Any]] = []

    full_policy = build_wrapper(base_policy, args, Method.FULL, 0.0)
    for suite, raw_obs in raw_by_suite.items():
        for i in range(args.warmup):
            _ = full_policy.infer(raw_obs)
        res = run_policy(full_policy, raw_obs, args.repeats, args.seed)
        # Full path does not report prefix length; pruned rows below fill this
        # with the actual measured full-prefix length for the same suite.
        flops_t = None
        rows.append({
            "method": "full",
            "prune_rate": 0.0,
            "suite": suite,
            "suffix_len": suffix_len,
            "flops_t_est": flops_t,
            **res,
        })
        print(json.dumps(rows[-1]), flush=True)

    # Run pruned methods.  Each wrapper is warmed per suite to remove JIT compile.
    for method in methods:
        for prune_rate in prune_rates:
            policy = build_wrapper(base_policy, args, method, prune_rate)
            for suite, raw_obs in raw_by_suite.items():
                for _ in range(args.warmup):
                    _ = policy.infer(raw_obs)
                res = run_policy(policy, raw_obs, args.repeats, args.seed + int(prune_rate * 1000))
                info = res["pruning_info"]
                prefix_len_after = int(info.get("prefix_len_after", 0) or info.get("kv_cache_prefix_len", 0) or 0)
                prefix_len_before = int(info.get("prefix_len_before", 0) or 0)
                rows.append({
                    "method": method.value,
                    "prune_rate": float(prune_rate),
                    "suite": suite,
                    "suffix_len": suffix_len,
                    "flops_t_est": estimate_rollout_flops_t(prefix_len_after, suffix_len, dims, args.num_steps),
                    "full_flops_t_est": estimate_rollout_flops_t(prefix_len_before, suffix_len, dims, args.num_steps),
                    **res,
                })
                print(json.dumps(rows[-1]), flush=True)

    # Fill full FLOPs from the measured full-prefix length in pruned rows.
    full_prefix_by_suite: dict[str, int] = {}
    for row in rows:
        info = row.get("pruning_info", {})
        if row["method"] != "full" and int(info.get("prefix_len_before", 0) or 0) > 0:
            full_prefix_by_suite[row["suite"]] = int(info["prefix_len_before"])
    for row in rows:
        if row["method"] == "full":
            p = full_prefix_by_suite.get(row["suite"])
            if p:
                row["flops_t_est"] = estimate_rollout_flops_t(p, suffix_len, dims, args.num_steps)

    full_latency_by_suite = {
        row["suite"]: row["infer_ms_mean"]
        for row in rows
        if row["method"] == "full"
    }
    for row in rows:
        base = full_latency_by_suite.get(row["suite"])
        row["speedup_vs_full"] = float(base / row["infer_ms_mean"]) if base and row["infer_ms_mean"] else None

    summary = {
        "args": sanitize(vars(args)),
        "model_dims": dims,
        "suffix_len": suffix_len,
        "rows": rows,
    }
    (out_dir / "pi05_efficiency_rows.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Aggregate over suites.
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["method"], float(row["prune_rate"])), []).append(row)
    agg = []
    for (method, prune), group in sorted(grouped.items(), key=lambda x: (x[0][0] != "full", x[0][0], x[0][1])):
        agg.append({
            "method": method,
            "prune_rate": prune,
            "latency_ms": float(statistics.mean(r["infer_ms_mean"] for r in group)),
            "latency_std_ms": float(statistics.mean(r["infer_ms_std"] for r in group)),
            "selector_ms": float(statistics.mean(r["selector_overhead_ms_mean"] for r in group)),
            "flops_t": float(statistics.mean(r["flops_t_est"] for r in group if r["flops_t_est"] is not None)),
            "speedup": float(statistics.mean(r["speedup_vs_full"] for r in group if r["speedup_vs_full"] is not None)),
            "visual_tokens_before": int(statistics.mean(int(r["pruning_info"].get("num_visual_tokens", 768) or 768) for r in group)),
            "visual_tokens_after": int(statistics.mean(int(r["pruning_info"].get("num_visual_kept", 768) or 768) for r in group)),
            "prefix_len_after": int(statistics.mean(int(r["pruning_info"].get("prefix_len_after", 0) or r["pruning_info"].get("kv_cache_prefix_len", 0) or 0) for r in group)),
        })
    (out_dir / "pi05_efficiency_summary.json").write_text(json.dumps({"model_dims": dims, "rows": agg}, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY")
    print(json.dumps({"model_dims": dims, "rows": agg}, indent=2), flush=True)


if __name__ == "__main__":
    main()
