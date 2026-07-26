#!/usr/bin/env python3
"""Aggregate OpenVLA-OFT Gate online LIBERO results against full baseline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
PRUNES = [0.1, 0.3, 0.5, 0.7]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_root", required=True)
    p.add_argument("--run_prefix", required=True)
    p.add_argument("--version_name", default="OpenVLA-OFT Gate V1")
    p.add_argument("--output_csv", required=True)
    p.add_argument("--output_aggregate_csv", required=True)
    p.add_argument("--output_md", required=True)
    return p.parse_args()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def timing(obj):
    return obj.get("chunk_timing_mean", {})


def mean_weighted(rows, key):
    xs = [(r.get(key), r.get("episodes") or 0) for r in rows if r.get(key) is not None]
    den = sum(n for _, n in xs)
    return sum(float(x) * n for x, n in xs) / den if den else None


def main():
    args = parse_args()
    root = Path(args.eval_root)
    rows = []
    baselines = {}

    for suite in SUITES:
        run = f"{args.run_prefix}_full_{suite}_50x10tasks"
        path = root / run / "summary.json"
        if not path.exists():
            rows.append({"version": "Full baseline", "suite": suite, "missing": True, "run_name": run, "summary_path": str(path)})
            continue
        obj = load(path)
        t = timing(obj)
        row = {
            "version": "Full baseline",
            "suite": suite,
            "prune_rate": 0.0,
            "keep_ratio": 1.0,
            "episodes": obj.get("total_episodes"),
            "successes": obj.get("total_successes"),
            "success_rate": obj.get("success_rate"),
            "baseline_success_rate": obj.get("success_rate"),
            "success_vs_baseline_pct": 100.0,
            "forward_ms": t.get("pruned_ms"),
            "policy_ms": t.get("total_server_ms"),
            "client_ms": t.get("client_roundtrip_ms"),
            "score_ms": t.get("score_ms"),
            "anchor_ms": t.get("anchor_ms"),
            "forward_speedup": 1.0,
            "policy_speedup": 1.0,
            "client_speedup": 1.0,
            "run_name": run,
            "summary_path": str(path),
        }
        baselines[suite] = row
        rows.append(row)

    for suite in SUITES:
        base = baselines.get(suite)
        for prune in PRUNES:
            tag = f"{int(round(prune * 100)):02d}"
            run = f"{args.run_prefix}_gate_{suite}_prune{tag}_50x10tasks"
            path = root / run / "summary.json"
            if not path.exists():
                rows.append({"version": args.version_name, "suite": suite, "prune_rate": prune, "keep_ratio": 1 - prune, "missing": True, "run_name": run, "summary_path": str(path)})
                continue
            obj = load(path)
            t = timing(obj)
            success = obj.get("success_rate")
            forward = t.get("pruned_ms")
            policy = t.get("total_server_ms")
            client = t.get("client_roundtrip_ms")
            rows.append(
                {
                    "version": args.version_name,
                    "suite": suite,
                    "prune_rate": prune,
                    "keep_ratio": 1 - prune,
                    "episodes": obj.get("total_episodes"),
                    "successes": obj.get("total_successes"),
                    "success_rate": success,
                    "baseline_success_rate": None if not base else base["success_rate"],
                    "success_vs_baseline_pct": None if not base or not base["success_rate"] else 100.0 * success / base["success_rate"],
                    "forward_ms": forward,
                    "policy_ms": policy,
                    "client_ms": client,
                    "score_ms": t.get("score_ms"),
                    "anchor_ms": t.get("anchor_ms"),
                    "forward_speedup": None if not base or not forward else base["forward_ms"] / forward,
                    "policy_speedup": None if not base or not policy else base["policy_ms"] / policy,
                    "client_speedup": None if not base or not client else base["client_ms"] / client,
                    "run_name": run,
                    "summary_path": str(path),
                }
            )

    fields = [
        "version", "suite", "prune_rate", "keep_ratio", "episodes", "successes", "success_rate",
        "baseline_success_rate", "success_vs_baseline_pct", "forward_ms", "policy_ms", "client_ms",
        "score_ms", "anchor_ms", "forward_speedup", "policy_speedup", "client_speedup", "run_name", "summary_path", "missing",
    ]
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    agg = []
    for version in ["Full baseline", args.version_name]:
        keys = [0.0] if version == "Full baseline" else PRUNES
        version_rows = [r for r in rows if r.get("version") == version and not r.get("missing")]
        for prune in keys:
            vals = [r for r in version_rows if abs(float(r.get("prune_rate", 0.0)) - prune) < 1e-9]
            if not vals:
                continue
            episodes = sum(int(r.get("episodes") or 0) for r in vals)
            successes = sum(int(r.get("successes") or 0) for r in vals)
            sr = successes / episodes if episodes else None
            base_sr = mean_weighted(vals, "baseline_success_rate")
            agg.append(
                {
                    "version": version,
                    "prune_rate": prune,
                    "keep_ratio": 1 - prune,
                    "suites": len(vals),
                    "episodes": episodes,
                    "successes": successes,
                    "success_rate": sr,
                    "baseline_success_rate": base_sr,
                    "success_vs_baseline_pct": None if not base_sr else 100.0 * sr / base_sr,
                    "forward_ms": mean_weighted(vals, "forward_ms"),
                    "policy_ms": mean_weighted(vals, "policy_ms"),
                    "client_ms": mean_weighted(vals, "client_ms"),
                    "score_ms": mean_weighted(vals, "score_ms"),
                    "anchor_ms": mean_weighted(vals, "anchor_ms"),
                    "forward_speedup": mean_weighted(vals, "forward_speedup"),
                    "policy_speedup": mean_weighted(vals, "policy_speedup"),
                    "client_speedup": mean_weighted(vals, "client_speedup"),
                }
            )

    with open(args.output_aggregate_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(agg[0].keys()) if agg else ["version"])
        writer.writeheader()
        writer.writerows(agg)

    def pct(x):
        return "NA" if x is None else f"{100 * float(x):.1f}%"

    def pct_rel(x):
        return "NA" if x is None else f"{float(x):.1f}%"

    def num(x):
        return "NA" if x is None else f"{float(x):.2f}"

    lines = [
        "# OpenVLA-OFT Gate V1 Online LIBERO Comparison",
        "",
        "| version | prune | keep | suites | episodes | success | vs full success | forward speedup | policy speedup | client speedup | policy ms | score ms | anchor ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in agg:
        lines.append(
            f"| {r['version']} | {r['prune_rate']:.1f} | {r['keep_ratio']:.1f} | {r['suites']} | {r['episodes']} | "
            f"{pct(r['success_rate'])} | {pct_rel(r['success_vs_baseline_pct'])} | {num(r['forward_speedup'])}x | "
            f"{num(r['policy_speedup'])}x | {num(r['client_speedup'])}x | {num(r['policy_ms'])} | {num(r['score_ms'])} | {num(r.get('anchor_ms'))} |"
        )
    lines += ["", f"Detail CSV: `{args.output_csv}`", f"Aggregate CSV: `{args.output_aggregate_csv}`"]
    Path(args.output_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.output_csv}")
    print(f"wrote {args.output_aggregate_csv}")
    print(f"wrote {args.output_md}")


if __name__ == "__main__":
    main()
