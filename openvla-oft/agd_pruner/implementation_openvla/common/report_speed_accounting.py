#!/usr/bin/env python3
"""Report online success with several speedup accounting conventions.

The online LIBERO summaries contain end-to-end-ish server timing
(`total_server_ms`) and the pruned LLM/action-head timing (`pruned_ms`).
Papers often report either measured model-forward latency or theoretical
LLM FLOPs reduction.  This script prints all of them side-by-side so small
systems overhead does not get mistaken for pruning efficiency.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
PRUNES = [0.1, 0.3, 0.5, 0.7]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--full_root", default="eval_outputs")
    p.add_argument("--full_prefix", default=None)
    p.add_argument("--gate_root", default="outputs/causal_pruning_v1_gate_rank_retune_online_eval")
    p.add_argument("--gate_prefix", default="openvla_v1_retune_rank_selected")
    p.add_argument("--fastv_root", default="outputs/fastv_openvla_oft_v1_online_eval")
    p.add_argument("--fastv_prefix", default="openvla_oft_v1_fastv_official")
    p.add_argument("--output_csv", default="outputs/speed_accounting_report.csv")
    p.add_argument("--output_md", default="outputs/speed_accounting_report.md")
    p.add_argument("--num_layers", type=int, default=32)
    p.add_argument("--hidden_size", type=int, default=4096)
    p.add_argument("--ffn_size", type=int, default=11008)
    p.add_argument("--fastv_k", type=int, default=3)
    p.add_argument(
        "--nonvisual_tokens",
        type=int,
        default=96,
        help="Approximate non-vision sequence length: BOS/text/action/proprio tokens. "
        "Only affects theoretical paper-style speedup.",
    )
    return p.parse_args()


def load_summary(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def timing(obj):
    return obj.get("chunk_timing_mean", {}) if obj else {}


def wmean(rows, key):
    vals = [(r.get(key), r.get("episodes") or 0) for r in rows if r.get(key) is not None]
    den = sum(n for _, n in vals)
    return sum(float(v) * n for v, n in vals) / den if den else None


def layer_flops(seq_len: float, hidden_size: int, ffn_size: int):
    n = float(seq_len)
    d = float(hidden_size)
    m = float(ffn_size)
    return 4.0 * n * d * d + 2.0 * n * n * d + 2.0 * n * d * m


def theoretical_speedup(
    num_vis: float,
    kept: float,
    nonvis: int,
    layers: int,
    hidden_size: int,
    ffn_size: int,
    fastv_k: int | None = None,
):
    full_len = float(num_vis) + float(nonvis)
    kept_len = float(kept) + float(nonvis)
    if full_len <= 0 or kept_len <= 0:
        return {}
    # Linear terms approximate QKV/O/MLP costs; quadratic terms approximate attention matrix costs.
    if fastv_k is None:
        linear_cost = layers * kept_len
        attn_cost = layers * kept_len * kept_len
        exact_cost = layers * layer_flops(kept_len, hidden_size, ffn_size)
    else:
        k = max(0, min(int(fastv_k), int(layers)))
        linear_cost = k * full_len + (layers - k) * kept_len
        attn_cost = k * full_len * full_len + (layers - k) * kept_len * kept_len
        exact_cost = k * layer_flops(full_len, hidden_size, ffn_size) + (layers - k) * layer_flops(
            kept_len, hidden_size, ffn_size
        )
    full_linear = layers * full_len
    full_attn = layers * full_len * full_len
    full_exact = layers * layer_flops(full_len, hidden_size, ffn_size)
    # A simple mixed proxy.  The exact coefficient depends on hidden/intermediate dim,
    # kernel implementation, cache, and batch shape; report it only as a trend proxy.
    full_mixed = full_linear + full_attn / full_len
    mixed_cost = linear_cost + attn_cost / full_len
    return {
        "theory_linear_speedup": full_linear / linear_cost,
        "theory_attention_speedup": full_attn / attn_cost,
        "theory_mixed_speedup": full_mixed / mixed_cost,
        "flops_ratio_pct": 100.0 * exact_cost / full_exact,
        "flops_speedup": full_exact / exact_cost,
    }


def collect_method(name, root, prefix, kind, full_by_suite, args):
    rows = []
    for prune in PRUNES:
        tag = f"{int(round(prune * 100)):02d}"
        vals = []
        for suite in SUITES:
            if kind == "gate":
                run = f"{prefix}_gate_{suite}_prune{tag}_50x10tasks"
            elif kind == "fastv":
                run = f"{prefix}_fastv_{suite}_prune{tag}_50x10tasks"
            else:
                raise ValueError(kind)
            obj = load_summary(Path(root) / run / "summary.json")
            if obj is None:
                continue
            base = full_by_suite.get(suite)
            t = timing(obj)
            bt = timing(base)
            vals.append(
                {
                    "method": name,
                    "prune_rate": prune,
                    "suite": suite,
                    "episodes": obj.get("total_episodes"),
                    "successes": obj.get("total_successes"),
                    "success_rate": obj.get("success_rate"),
                    "forward_ms": t.get("pruned_ms"),
                    "server_ms": t.get("total_server_ms"),
                    "client_ms": t.get("client_roundtrip_ms"),
                    "score_ms": t.get("score_ms"),
                    "anchor_ms": t.get("anchor_ms"),
            "kept_tokens": t.get("kept_tokens"),
            "num_vis_tokens": t.get("num_vis_tokens"),
            "nonvisual_tokens": t.get("nonvisual_tokens"),
            "full_seq_tokens": t.get("full_seq_tokens"),
            "pruned_seq_tokens": t.get("pruned_seq_tokens"),
                    "base_forward_ms": bt.get("pruned_ms"),
                    "base_server_ms": bt.get("total_server_ms"),
                    "base_client_ms": bt.get("client_roundtrip_ms"),
                }
            )
        if not vals:
            rows.append({"method": name, "prune_rate": prune, "missing": True})
            continue
        episodes = sum(int(v.get("episodes") or 0) for v in vals)
        successes = sum(int(v.get("successes") or 0) for v in vals)
        kept = wmean(vals, "kept_tokens")
        nvis = wmean(vals, "num_vis_tokens")
        nonvis = wmean(vals, "nonvisual_tokens")
        theory = theoretical_speedup(
            nvis or 512,
            kept or (1.0 - prune) * 512,
            int(round(nonvis or args.nonvisual_tokens)),
            args.num_layers,
            args.hidden_size,
            args.ffn_size,
            args.fastv_k if kind == "fastv" else None,
        )
        fwd = wmean(vals, "forward_ms")
        srv = wmean(vals, "server_ms")
        cli = wmean(vals, "client_ms")
        bfwd = wmean(vals, "base_forward_ms")
        bsrv = wmean(vals, "base_server_ms")
        bcli = wmean(vals, "base_client_ms")
        rows.append(
            {
                "method": name,
                "prune_rate": prune,
                "keep_ratio": 1.0 - prune,
                "episodes": episodes,
                "successes": successes,
                "success_rate": successes / episodes if episodes else None,
                "forward_ms": fwd,
                "server_ms": srv,
                "client_ms": cli,
                "score_ms": wmean(vals, "score_ms"),
                "anchor_ms": wmean(vals, "anchor_ms"),
                "kept_tokens": kept,
                "num_vis_tokens": nvis,
                "nonvisual_tokens": nonvis,
                "measured_forward_speedup": None if not fwd else bfwd / fwd,
                "measured_server_speedup": None if not srv else bsrv / srv,
                "measured_client_speedup": None if not cli else bcli / cli,
                **theory,
            }
        )
    return rows


def main():
    args = parse_args()
    full_by_suite = {}
    full_rows = []
    for suite in SUITES:
        if args.full_prefix:
            obj = load_summary(Path(args.full_root) / f"{args.full_prefix}_full_{suite}_50x10tasks" / "summary.json")
        else:
            obj = load_summary(Path(args.full_root) / suite / "summary.json")
        if obj is None:
            continue
        full_by_suite[suite] = obj
        t = timing(obj)
        full_rows.append(
            {
                "method": "Full",
                "prune_rate": 0.0,
                "keep_ratio": 1.0,
                "episodes": obj.get("total_episodes"),
                "successes": obj.get("total_successes"),
                "success_rate": obj.get("success_rate"),
                "forward_ms": t.get("pruned_ms"),
                "server_ms": t.get("total_server_ms"),
                "client_ms": t.get("client_roundtrip_ms"),
                "score_ms": t.get("score_ms"),
                "anchor_ms": t.get("anchor_ms"),
                "kept_tokens": t.get("kept_tokens"),
                "num_vis_tokens": t.get("num_vis_tokens"),
                "nonvisual_tokens": t.get("nonvisual_tokens"),
                "measured_forward_speedup": 1.0,
                "measured_server_speedup": 1.0,
                "measured_client_speedup": 1.0,
                "theory_linear_speedup": 1.0,
                "theory_attention_speedup": 1.0,
                "theory_mixed_speedup": 1.0,
            }
        )

    fs = sum(int(r.get("successes") or 0) for r in full_rows)
    fe = sum(int(r.get("episodes") or 0) for r in full_rows)
    rows = [
        {
            "method": "Full",
            "prune_rate": 0.0,
            "keep_ratio": 1.0,
            "episodes": fe,
            "successes": fs,
            "success_rate": fs / fe if fe else None,
            "forward_ms": wmean(full_rows, "forward_ms"),
            "server_ms": wmean(full_rows, "server_ms"),
            "client_ms": wmean(full_rows, "client_ms"),
            "score_ms": wmean(full_rows, "score_ms"),
            "anchor_ms": wmean(full_rows, "anchor_ms"),
            "kept_tokens": wmean(full_rows, "kept_tokens"),
            "num_vis_tokens": wmean(full_rows, "num_vis_tokens"),
            "nonvisual_tokens": wmean(full_rows, "nonvisual_tokens"),
            "measured_forward_speedup": 1.0,
            "measured_server_speedup": 1.0,
            "measured_client_speedup": 1.0,
            "theory_linear_speedup": 1.0,
            "theory_attention_speedup": 1.0,
            "theory_mixed_speedup": 1.0,
            "flops_ratio_pct": 100.0,
            "flops_speedup": 1.0,
        }
    ]
    rows += collect_method("V1-retune Gate", args.gate_root, args.gate_prefix, "gate", full_by_suite, args)
    rows += collect_method("FastV", args.fastv_root, args.fastv_prefix, "fastv", full_by_suite, args)

    fields = [
        "method",
        "prune_rate",
        "keep_ratio",
        "episodes",
        "successes",
        "success_rate",
        "forward_ms",
        "server_ms",
        "client_ms",
        "score_ms",
        "anchor_ms",
        "kept_tokens",
        "num_vis_tokens",
        "nonvisual_tokens",
        "measured_forward_speedup",
        "measured_server_speedup",
        "measured_client_speedup",
        "theory_linear_speedup",
        "theory_attention_speedup",
        "theory_mixed_speedup",
        "flops_ratio_pct",
        "flops_speedup",
        "missing",
    ]
    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    def pct(x):
        return "NA" if x is None else f"{100 * float(x):.2f}%"

    def num(x):
        return "NA" if x is None else f"{float(x):.2f}"

    lines = [
        "# OpenVLA-OFT Speed Accounting Report",
        "",
        f"- `measured_server_speedup`: `/act` server wall-clock, includes prepare/ViT/projector/Gate/action-head/Python overhead.",
        f"- `measured_forward_speedup`: measured pruned LLM + action-head segment from `pruned_ms`.",
        f"- `theory_*_speedup`: paper-style token-count estimate with `nonvisual_tokens={args.nonvisual_tokens}`, `layers={args.num_layers}`, `fastv_k={args.fastv_k}`.",
        "",
        "| method | prune | success | FLOPs (%) | FLOPs speed | fwd ms | server ms | anchor ms | measured fwd speed | measured server speed | kept |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r.get("missing"):
            continue
        lines.append(
            f"| {r['method']} | {float(r['prune_rate']):.1f} | {pct(r.get('success_rate'))} | "
            f"{num(r.get('flops_ratio_pct'))} | {num(r.get('flops_speedup'))}x | "
            f"{num(r.get('forward_ms'))} | {num(r.get('server_ms'))} | {num(r.get('anchor_ms'))} | "
            f"{num(r.get('measured_forward_speedup'))}x | {num(r.get('measured_server_speedup'))}x | "
            f"{num(r.get('kept_tokens'))} |"
        )
    out_md = Path(args.output_md)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_csv}")
    print(f"wrote {out_md}")


if __name__ == "__main__":
    main()
