#!/usr/bin/env python3
"""Summarize a sequential latency subset benchmark.

The benchmark intentionally runs methods sequentially on one GPU, then reports
the server-side action-chunk latency (`total_server_ms`) as the primary
end-to-end policy latency, plus the narrower LLM/action-head latency
(`pruned_ms`) and a paper-style FLOPs proxy.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


METHOD_NAMES = {
    "full": "Full",
    "ours": "Ours",
    "fastv": "FastV",
    "vla_iap": "VLA-IAP",
    "vla_adp": "VLA-ADP",
    "specprune_vla": "SpecPrune-VLA",
    "vla_pruner": "VLA-Pruner",
    "vla_cache": "VLA-Cache",
    "vla_cache_prune": "VLA-Cache",
    "v1new": "V1-new Gate",
    "v11": "V1.1 Spatial",
    "temporal": "Temporal-only",
    "v12": "V1.2 Spatial+Temporal",
    "v14global": "V1.4-A Global-Causal",
    "v14adaptive": "V1.4-B View-Adaptive",
    "comp_mmr": "Causal+MMR",
    "comp_view": "Causal+ViewBudget",
    "comp_mmr_view": "Causal+MMR+View",
    "comp_full": "Causal+MMR+View+Memory",
    "v13s": "V1.3-S Semantic",
    "v13m": "V1.3-M Motion",
    "v13g": "V1.3-G Geometric",
    "v13all": "V1.3-All Anchors",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_root", required=True)
    p.add_argument("--run_prefix", required=True)
    p.add_argument("--suite", default=None, help="Deprecated single-suite argument.")
    p.add_argument("--suites", nargs="*", default=None)
    p.add_argument("--methods", nargs="*", default=["v1new", "v11", "temporal", "v12"])
    p.add_argument("--prune_rates", nargs="*", type=float, default=[0.1, 0.3, 0.5, 0.7])
    p.add_argument("--output_csv", required=True)
    p.add_argument("--output_md", required=True)
    p.add_argument("--num_layers", type=int, default=32)
    p.add_argument("--hidden_size", type=int, default=4096)
    p.add_argument("--ffn_size", type=int, default=11008)
    return p.parse_args()


def load_summary(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def chunk_count(run_dir: Path, summary: dict | None):
    if summary is None:
        return 0
    if summary.get("total_chunk_requests") is not None:
        return int(summary.get("total_chunk_requests") or 0)
    episodes = run_dir / "episodes.jsonl"
    if episodes.exists():
        total = 0
        with episodes.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                total += int(rec.get("num_chunk_requests") or 0)
        if total > 0:
            return total
    return int(summary.get("total_episodes") or 0)


def layer_flops(seq_len: float, hidden_size: int, ffn_size: int):
    n = float(seq_len)
    d = float(hidden_size)
    m = float(ffn_size)
    # Match the add-oft LLaMA FLOPs estimator:
    # Q/K/V/O projections + attention matmuls + gate/up/down MLP projections.
    return 4.0 * n * d * d + 2.0 * n * n * d + 3.0 * n * d * m


def dense_decoder_flops(seq_len: float, layers: int, hidden_size: int, ffn_size: int):
    return layers * layer_flops(seq_len, hidden_size, ffn_size)


def layer_pruned_flops(
    full_len: float,
    pruned_len: float,
    prune_after_layer: int,
    layers: int,
    hidden_size: int,
    ffn_size: int,
):
    """FLOPs for FastV/VLA-Pruner style in-layer pruning.

    The add-oft implementation computes the pruning scores after executing
    `prune_after_layer`, then shortens hidden_states for later layers. Thus
    layers [0, prune_after_layer] run on the dense sequence and the remaining
    layers run on the pruned sequence.
    """
    full_layers = max(0, min(layers, int(prune_after_layer) + 1))
    pruned_layers = max(0, layers - full_layers)
    return (
        full_layers * layer_flops(full_len, hidden_size, ffn_size)
        + pruned_layers * layer_flops(pruned_len, hidden_size, ffn_size)
    )


def flops_metrics_pre_llm(num_vis: float, kept: float, nonvis: float, layers: int, hidden_size: int, ffn_size: int):
    full_len = float(num_vis) + float(nonvis)
    pruned_len = float(kept) + float(nonvis)
    if full_len <= 0 or pruned_len <= 0:
        return None, None, None, None, None, None
    full = dense_decoder_flops(full_len, layers, hidden_size, ffn_size)
    pruned = dense_decoder_flops(pruned_len, layers, hidden_size, ffn_size)
    return full, pruned, 100.0 * pruned / full, full / pruned, "pre_llm_real_token_delete", None


def _summary_args(summary: dict | None):
    return summary.get("args", {}) if summary else {}


def infer_token_counts(method_key, prune, summary):
    t = timing(summary)
    num_vis = t.get("num_vis_tokens")
    if num_vis is None:
        num_vis = 512.0
    num_vis = float(num_vis)

    nonvis = t.get("nonvisual_tokens")
    if nonvis is None:
        # OpenVLA-OFT server reports roughly 90 non-visual tokens on the LIBERO
        # latency subset.  External add-oft summaries do not expose this value,
        # so use the same model-family default rather than a larger generic 96.
        nonvis = 90.0
    nonvis = float(nonvis)

    kept = t.get("kept_tokens")
    if kept is None and method_key == "full":
        kept = num_vis
    if kept is None:
        kept = max(1.0, round((1.0 - float(prune)) * num_vis))
    kept = float(kept)
    return num_vis, kept, nonvis


def flops_metrics_for_method(method_key, prune, summary, layers: int, hidden_size: int, ffn_size: int):
    num_vis, kept, nonvis = infer_token_counts(method_key, prune, summary)
    full_len = num_vis + nonvis
    pruned_len = kept + nonvis
    if full_len <= 0 or pruned_len <= 0:
        return None, None, None, None, None, None

    full = dense_decoder_flops(full_len, layers, hidden_size, ffn_size)
    args = _summary_args(summary)

    if method_key == "full":
        pruned = full
        accounting = "dense_full"
        layer = None
    elif method_key in {"ours", "vla_iap", "vla_adp", "specprune_vla", "v1new", "v11", "temporal", "v12", "v14global", "v14adaptive", "comp_mmr", "comp_view", "comp_mmr_view", "comp_full", "v13s", "v13m", "v13g", "v13all"}:
        pruned = dense_decoder_flops(pruned_len, layers, hidden_size, ffn_size)
        accounting = "pre_llm_real_token_delete"
        layer = None
    elif method_key == "fastv":
        layer = int(args.get("fastv_k") if args.get("fastv_k") is not None else 3)
        pruned = layer_pruned_flops(full_len, pruned_len, layer, layers, hidden_size, ffn_size)
        accounting = f"layer_pruning_after_layer_{layer}"
    elif method_key == "vla_pruner":
        layer = int(args.get("vla_pruner_layer") if args.get("vla_pruner_layer") is not None else 15)
        pruned = layer_pruned_flops(full_len, pruned_len, layer, layers, hidden_size, ffn_size)
        accounting = f"layer_pruning_after_layer_{layer}"
    elif method_key in {"vla_cache", "vla_cache_prune"}:
        # VLA-Cache is a temporal KV-reuse method, not a fixed token-budget
        # pruning method.  Without per-frame reusable-patch/KV statistics, using
        # the requested prune ratio here would be false accounting.
        return full, None, None, None, "kv_cache_requires_runtime_reuse_stats", None
    else:
        pruned = dense_decoder_flops(pruned_len, layers, hidden_size, ffn_size)
        accounting = "pre_llm_real_token_delete_default"
        layer = None

    return full, pruned, 100.0 * pruned / full, full / pruned, accounting, layer


def safe_div(a, b):
    if a is None or b in (None, 0):
        return None
    return float(a) / float(b)


def timing(summary):
    return summary.get("chunk_timing_mean", {}) if summary else {}


def row_from_summary(method_key, method_name, prune, suite, run_dir, summary, full_timing, args):
    if summary is None:
        return {
            "suite": suite,
            "method": method_name,
            "method_key": method_key,
            "prune_rate": prune,
            "missing": True,
        }
    t = timing(summary)
    policy_ms = t.get("total_server_ms")
    llm_ms = t.get("pruned_ms")
    full_policy = full_timing.get("total_server_ms")
    full_llm = full_timing.get("pruned_ms")
    inferred_num_vis, inferred_kept, inferred_nonvis = infer_token_counts(method_key, prune, summary)
    full_flops, pruned_flops, flops_pct, flops_speed, flops_accounting, effective_layer = flops_metrics_for_method(
        method_key,
        prune,
        summary,
        args.num_layers,
        args.hidden_size,
        args.ffn_size,
    )
    return {
        "suite": suite,
        "method": method_name,
        "method_key": method_key,
        "prune_rate": prune,
        "episodes": summary.get("total_episodes"),
        "successes": summary.get("total_successes"),
        "success_rate": summary.get("success_rate"),
        "chunk_count": chunk_count(run_dir, summary),
        "prepare_ms": t.get("prepare_ms"),
        "score_ms": t.get("score_ms"),
        "selection_ms": t.get("selection_ms"),
        "anchor_ms": t.get("anchor_ms"),
        "overhead_ms": t.get("overhead_ms"),
        "llm_action_ms": llm_ms,
        "policy_latency_ms": policy_ms,
        "policy_fps": safe_div(1000.0, policy_ms),
        "server_latency_ms": policy_ms,
        "client_roundtrip_ms": t.get("client_roundtrip_ms"),
        "policy_speedup": safe_div(full_policy, policy_ms),
        "server_speedup": safe_div(full_policy, policy_ms),
        "llm_speedup": safe_div(full_llm, llm_ms),
        "full_flops_t": None if full_flops is None else full_flops / 1e12,
        "pruned_flops_t": None if pruned_flops is None else pruned_flops / 1e12,
        "flops_pct": flops_pct,
        "flops_speedup": flops_speed,
        "flops_accounting": flops_accounting,
        "effective_pruning_layer": effective_layer,
        "kept_tokens": t.get("kept_tokens") if t.get("kept_tokens") is not None else inferred_kept,
        "num_vis_tokens": t.get("num_vis_tokens") if t.get("num_vis_tokens") is not None else inferred_num_vis,
        "nonvisual_tokens": t.get("nonvisual_tokens") if t.get("nonvisual_tokens") is not None else inferred_nonvis,
        "run_name": summary.get("args", {}).get("run_name"),
    }


def weighted_mean(rows, key, weight_key="chunk_count"):
    vals = []
    for row in rows:
        val = row.get(key)
        if val is None:
            continue
        weight = row.get(weight_key) or row.get("episodes") or 1
        vals.append((float(val), float(weight)))
    if not vals:
        return None
    den = sum(w for _, w in vals)
    return sum(v * w for v, w in vals) / den if den else None


def aggregate_rows(detail_rows, full_detail_rows):
    full_episodes = sum(int(r.get("episodes") or 0) for r in full_detail_rows)
    full_successes = sum(int(r.get("successes") or 0) for r in full_detail_rows)
    agg_full_timing = {
        "total_server_ms": weighted_mean(full_detail_rows, "policy_latency_ms"),
        "pruned_ms": weighted_mean(full_detail_rows, "llm_action_ms"),
    }
    groups = {}
    for row in detail_rows:
        if row.get("missing"):
            continue
        key = (row["method_key"], float(row["prune_rate"]))
        groups.setdefault(key, []).append(row)

    out = []
    for (method_key, prune), rows in sorted(groups.items(), key=lambda x: (x[0][1], x[0][0])):
        method = rows[0]["method"]
        episodes = sum(int(r.get("episodes") or 0) for r in rows)
        successes = sum(int(r.get("successes") or 0) for r in rows)
        success_rate = successes / episodes if episodes else None
        policy_ms = weighted_mean(rows, "policy_latency_ms")
        llm_ms = weighted_mean(rows, "llm_action_ms")
        out.append(
            {
                "suite": "overall",
                "method": method,
                "method_key": method_key,
                "prune_rate": prune,
                "episodes": episodes,
                "successes": successes,
                "success_rate": success_rate,
                "chunk_count": sum(int(r.get("chunk_count") or 0) for r in rows),
                "prepare_ms": weighted_mean(rows, "prepare_ms"),
                "score_ms": weighted_mean(rows, "score_ms"),
                "selection_ms": weighted_mean(rows, "selection_ms"),
                "anchor_ms": weighted_mean(rows, "anchor_ms"),
                "overhead_ms": weighted_mean(rows, "overhead_ms"),
                "llm_action_ms": llm_ms,
                "policy_latency_ms": policy_ms,
                "policy_fps": safe_div(1000.0, policy_ms),
                "server_latency_ms": policy_ms,
                "client_roundtrip_ms": weighted_mean(rows, "client_roundtrip_ms"),
                "policy_speedup": safe_div(agg_full_timing["total_server_ms"], policy_ms),
                "server_speedup": safe_div(agg_full_timing["total_server_ms"], policy_ms),
                "llm_speedup": safe_div(agg_full_timing["pruned_ms"], llm_ms),
                "full_flops_t": weighted_mean(rows, "full_flops_t"),
                "pruned_flops_t": weighted_mean(rows, "pruned_flops_t"),
                "flops_pct": weighted_mean(rows, "flops_pct"),
                "flops_speedup": None if weighted_mean(rows, "flops_pct") in (None, 0) else 100.0 / weighted_mean(rows, "flops_pct"),
                "flops_accounting": rows[0].get("flops_accounting"),
                "effective_pruning_layer": weighted_mean(rows, "effective_pruning_layer"),
                "kept_tokens": weighted_mean(rows, "kept_tokens"),
                "num_vis_tokens": weighted_mean(rows, "num_vis_tokens"),
                "nonvisual_tokens": weighted_mean(rows, "nonvisual_tokens"),
            }
        )
    return out


def fmt_pct(x):
    return "NA" if x is None else f"{100.0 * float(x):.2f}%"


def fmt_num(x, suffix="", nd=2):
    return "NA" if x is None else f"{float(x):.{nd}f}{suffix}"


def main():
    args = parse_args()
    root = Path(args.eval_root)
    suites = args.suites or ([args.suite] if args.suite else None)
    if not suites:
        raise SystemExit("provide --suites or --suite")

    rows = []
    full_rows = []
    full_by_suite = {}
    for suite in suites:
        full_name = f"{args.run_prefix}_full_{suite}"
        full_dir = root / full_name
        full = load_summary(full_dir / "summary.json")
        if full is None:
            raise SystemExit(f"missing full summary: {full_dir / 'summary.json'}")
        full_by_suite[suite] = timing(full)
        full_row = row_from_summary("full", "Full", 0.0, suite, full_dir, full, timing(full), args)
        rows.append(full_row)
        full_rows.append(full_row)

    for suite in suites:
        for method_key in args.methods:
            method_name = METHOD_NAMES.get(method_key, method_key)
            for prune in args.prune_rates:
                tag = f"{int(round(prune * 100)):02d}"
                run = f"{args.run_prefix}_{method_key}_{suite}_prune{tag}"
                run_dir = root / run
                rows.append(
                    row_from_summary(
                        method_key,
                        method_name,
                        prune,
                        suite,
                        run_dir,
                        load_summary(run_dir / "summary.json"),
                        full_by_suite[suite],
                        args,
                    )
                )
    overall_rows = aggregate_rows(rows, full_rows)

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "suite",
        "method",
        "method_key",
        "prune_rate",
        "episodes",
        "successes",
        "success_rate",
        "chunk_count",
        "policy_latency_ms",
        "policy_fps",
        "policy_speedup",
        "server_latency_ms",
        "server_speedup",
        "llm_action_ms",
        "llm_speedup",
        "full_flops_t",
        "pruned_flops_t",
        "flops_pct",
        "flops_speedup",
        "flops_accounting",
        "effective_pruning_layer",
        "prepare_ms",
        "score_ms",
        "selection_ms",
        "anchor_ms",
        "overhead_ms",
        "client_roundtrip_ms",
        "kept_tokens",
        "num_vis_tokens",
        "nonvisual_tokens",
        "missing",
        "run_name",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in overall_rows + rows:
            w.writerow({k: row.get(k) for k in fields})

    lines = [
        "# OpenVLA-OFT Sequential Latency Subset Benchmark",
        "",
        f"- suites: `{', '.join(suites)}`",
        f"- eval root: `{root}`",
        "- primary latency: `policy_latency_ms = total_server_ms`, a server-side action-chunk query time.",
        "- `server_latency_ms/server_speedup` are explicit aliases of `policy_latency_ms/policy_speedup`; they correspond to the model server-side action-chunk latency, not HTTP round-trip or simulator time.",
        "- auxiliary latency: `llm_action_ms = pruned_ms`, the synchronized LLM/action-head segment.",
        "- Success rate is a task-covered sanity check for this latency subset, not a replacement for full 50-rollout LIBERO evaluation.",
        "",
        "## Overall",
        "",
        "| method | prune | success | server/policy latency | policy FPS | server/policy speed | LLM latency | LLM speed | full FLOPs (T) | pruned FLOPs (T) | FLOPs (%) | FLOPs speed | FLOPs accounting | layer | kept | prepare | score | selection | anchor | overhead | client | chunks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in overall_rows:
        lines.append(
            "| {method} | {prune:.1f} | {succ}/{eps} = {sr} | {policy} | {fps} | {ps} | {llm} | {ls} | {full_flops} | {pruned_flops} | {flops} | {fs} | {accounting} | {layer} | {kept} | {prep} | {score} | {sel} | {anchor} | {overhead} | {client} | {chunks} |".format(
                method=row["method"],
                prune=float(row["prune_rate"]),
                succ=row.get("successes"),
                eps=row.get("episodes"),
                sr=fmt_pct(row.get("success_rate")),
                policy=fmt_num(row.get("policy_latency_ms"), " ms"),
                fps=fmt_num(row.get("policy_fps"), ""),
                ps=fmt_num(row.get("policy_speedup"), "x"),
                llm=fmt_num(row.get("llm_action_ms"), " ms"),
                ls=fmt_num(row.get("llm_speedup"), "x"),
                full_flops=fmt_num(row.get("full_flops_t"), "T"),
                pruned_flops=fmt_num(row.get("pruned_flops_t"), "T"),
                flops=fmt_num(row.get("flops_pct")),
                fs=fmt_num(row.get("flops_speedup"), "x"),
                accounting=row.get("flops_accounting") or "NA",
                layer=fmt_num(row.get("effective_pruning_layer"), nd=0),
                kept=fmt_num(row.get("kept_tokens"), nd=0),
                prep=fmt_num(row.get("prepare_ms"), " ms"),
                score=fmt_num(row.get("score_ms"), " ms"),
                sel=fmt_num(row.get("selection_ms"), " ms"),
                anchor=fmt_num(row.get("anchor_ms"), " ms"),
                overhead=fmt_num(row.get("overhead_ms"), " ms"),
                client=fmt_num(row.get("client_roundtrip_ms"), " ms"),
                chunks=row.get("chunk_count"),
            )
        )
    lines.extend(
        [
            "",
            "## Per Suite",
            "",
        "| suite | method | prune | success | server/policy latency | policy FPS | server/policy speed | LLM latency | LLM speed | full FLOPs (T) | pruned FLOPs (T) | FLOPs (%) | FLOPs speed | FLOPs accounting | layer | kept | prepare | score | selection | anchor | overhead | client | chunks |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        if row.get("missing"):
            lines.append(f"| {row.get('suite')} | {row['method']} | {row['prune_rate']} | MISSING |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |")
            continue
        lines.append(
            "| {suite} | {method} | {prune:.1f} | {succ}/{eps} = {sr} | {policy} | {fps} | {ps} | {llm} | {ls} | {full_flops} | {pruned_flops} | {flops} | {fs} | {accounting} | {layer} | {kept} | {prep} | {score} | {sel} | {anchor} | {overhead} | {client} | {chunks} |".format(
                suite=row.get("suite"),
                method=row["method"],
                prune=float(row["prune_rate"]),
                succ=row.get("successes"),
                eps=row.get("episodes"),
                sr=fmt_pct(row.get("success_rate")),
                policy=fmt_num(row.get("policy_latency_ms"), " ms"),
                fps=fmt_num(row.get("policy_fps"), ""),
                ps=fmt_num(row.get("policy_speedup"), "x"),
                llm=fmt_num(row.get("llm_action_ms"), " ms"),
                ls=fmt_num(row.get("llm_speedup"), "x"),
                full_flops=fmt_num(row.get("full_flops_t"), "T"),
                pruned_flops=fmt_num(row.get("pruned_flops_t"), "T"),
                flops=fmt_num(row.get("flops_pct")),
                fs=fmt_num(row.get("flops_speedup"), "x"),
                accounting=row.get("flops_accounting") or "NA",
                layer=fmt_num(row.get("effective_pruning_layer"), nd=0),
                kept=fmt_num(row.get("kept_tokens"), nd=0),
                prep=fmt_num(row.get("prepare_ms"), " ms"),
                score=fmt_num(row.get("score_ms"), " ms"),
                sel=fmt_num(row.get("selection_ms"), " ms"),
                anchor=fmt_num(row.get("anchor_ms"), " ms"),
                overhead=fmt_num(row.get("overhead_ms"), " ms"),
                client=fmt_num(row.get("client_roundtrip_ms"), " ms"),
                chunks=row.get("chunk_count"),
            )
        )

    Path(args.output_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_csv}")
    print(f"wrote {args.output_md}")


if __name__ == "__main__":
    main()
