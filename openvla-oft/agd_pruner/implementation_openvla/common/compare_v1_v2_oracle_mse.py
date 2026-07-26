#!/usr/bin/env python3
"""Compare OpenVLA-OFT V1/V2 oracle pruning MSE results.

The table format mirrors the StarVLA oracle summaries: overall mean MSE,
paired win-rate on matched states, per-suite MSE, and a direct V1-vs-V2
gradient comparison.  It reads per-suite `oracle_details.jsonl` files produced
by `eval_oracle_mse.py`.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List


SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
METHODS = ["gradient", "action_attention", "text_attention", "vl_semantic_attention", "random"]
METHOD_LABELS = {
    "gradient": "Gradient",
    "action_attention": "Action Attn",
    "text_attention": "Text Attn",
    "vl_semantic_attention": "VL Semantic",
    "random": "Random",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--v1_root", required=True, help="Root with per-suite V1 oracle outputs")
    p.add_argument("--v2_root", required=True, help="Root with per-suite V2 oracle outputs")
    p.add_argument("--suites", nargs="+", default=SUITES)
    p.add_argument("--keeps", nargs="+", type=float, default=[0.9, 0.7, 0.5, 0.3])
    p.add_argument("--output_md", required=True)
    p.add_argument("--output_csv", required=True)
    p.add_argument("--output_v1_csv", default=None)
    p.add_argument("--output_v2_csv", default=None)
    return p.parse_args()


def read_rows(root: str | Path, suites: Iterable[str]) -> List[Dict]:
    root = Path(root)
    rows: List[Dict] = []
    for suite in suites:
        path = root / suite / "oracle_details.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    row["suite"] = row.get("suite", suite)
                    rows.append(row)
    return rows


def bucket(rows: List[Dict]) -> Dict:
    out = defaultdict(list)
    for r in rows:
        if r.get("method") == "full":
            continue
        keep = round(float(r["requested_keep_ratio"]), 2)
        out[(r["suite"], r["method"], keep)].append(float(r["mse"]))
    return out


def overall(rows: List[Dict], keep: float, method: str) -> float:
    vals = [
        float(r["mse"])
        for r in rows
        if r.get("method") == method and abs(float(r["requested_keep_ratio"]) - keep) < 0.005
    ]
    return mean(vals) if vals else float("nan")


def paired(rows: List[Dict], keep: float, lhs: str, rhs: str) -> float:
    by_state = defaultdict(dict)
    for r in rows:
        if abs(float(r["requested_keep_ratio"]) - keep) > 0.005:
            continue
        by_state[(r["suite"], int(r["state_index"]))][r["method"]] = float(r["mse"])
    total = 0
    wins = 0
    for mses in by_state.values():
        if lhs not in mses or rhs not in mses:
            continue
        total += 1
        wins += int(mses[lhs] < mses[rhs])
    return 100.0 * wins / total if total else float("nan")


def paired_cross(v1_rows: List[Dict], v2_rows: List[Dict], keep: float) -> float:
    v1 = {}
    v2 = {}
    for r in v1_rows:
        if r["method"] == "gradient" and abs(float(r["requested_keep_ratio"]) - keep) < 0.005:
            v1[(r["suite"], int(r["state_index"]))] = float(r["mse"])
    for r in v2_rows:
        if r["method"] == "gradient" and abs(float(r["requested_keep_ratio"]) - keep) < 0.005:
            v2[(r["suite"], int(r["state_index"]))] = float(r["mse"])
    keys = sorted(set(v1) & set(v2))
    if not keys:
        return float("nan")
    return 100.0 * sum(v1[k] < v2[k] for k in keys) / len(keys)


def write_flat_csv(path: str | Path, rows: List[Dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "suite",
        "state_index",
        "method",
        "requested_keep_ratio",
        "mse",
        "kept_tokens",
        "keep_ratio_actual",
        "full_forward_s",
        "pruned_forward_s",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def main() -> None:
    args = parse_args()
    keeps = [round(float(k), 2) for k in args.keeps]
    v1_rows = read_rows(args.v1_root, args.suites)
    v2_rows = read_rows(args.v2_root, args.suites)

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        fields = [
            "version",
            "suite",
            "keep",
            "gradient_mse",
            "action_attention_mse",
            "text_attention_mse",
            "vl_semantic_attention_mse",
            "random_mse",
            "grad/action",
            "grad/text",
            "grad/vl_semantic",
            "grad/random",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for version, rows in [("V1 self-action", v1_rows), ("V2 expert-residual", v2_rows)]:
            grouped = bucket(rows)
            for suite in ["ALL", *args.suites]:
                for keep in keeps:
                    vals = {}
                    for method in METHODS:
                        if suite == "ALL":
                            vals[method] = overall(rows, keep, method)
                        else:
                            mses = grouped.get((suite, method, keep), [])
                            vals[method] = mean(mses) if mses else float("nan")
                    g = vals["gradient"]
                    w.writerow(
                        {
                            "version": version,
                            "suite": suite,
                            "keep": keep,
                            "gradient_mse": g,
                            "action_attention_mse": vals["action_attention"],
                            "text_attention_mse": vals["text_attention"],
                            "vl_semantic_attention_mse": vals["vl_semantic_attention"],
                            "random_mse": vals["random"],
                            "grad/action": g / vals["action_attention"],
                            "grad/text": g / vals["text_attention"],
                            "grad/vl_semantic": g / vals["vl_semantic_attention"],
                            "grad/random": g / vals["random"],
                        }
                    )

    if args.output_v1_csv:
        write_flat_csv(args.output_v1_csv, v1_rows)
    if args.output_v2_csv:
        write_flat_csv(args.output_v2_csv, v2_rows)

    lines = [
        "# OpenVLA-OFT V1/V2 Gradient-Causal Oracle MSE Comparison",
        "",
        "Setting: LIBERO spatial/object/goal/10, 512 matched RLDS states per suite, real visual-token deletion, per-camera top-k, prune ratios 10/30/50/70% (keep ratios 90/70/50/30%).",
        "",
        "V1 uses `J_self = ||a_pred||^2`. V2 uses `J_residual = ||a_pred - a_expert||^2`. MSE is always measured between pruned action and full unpruned model action, matching the StarVLA oracle protocol.",
        "",
    ]

    for title, rows in [("V1 Self-Action", v1_rows), ("V2 Expert-Residual", v2_rows)]:
        lines += [
            f"## {title} Overall Mean MSE",
            "| prune | keep | Gradient | Action Attn | Text Attn | VL Semantic | Random | Grad/Action | Grad/Text | Grad/VL-Sem | Grad/Random |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for keep in keeps:
            vals = {m: overall(rows, keep, m) for m in METHODS}
            g = vals["gradient"]
            lines.append(
                f"| {(1.0 - keep) * 100:.0f}% | {keep * 100:.0f}% | {g:.7f} | {vals['action_attention']:.7f} | "
                f"{vals['text_attention']:.7f} | {vals['vl_semantic_attention']:.7f} | "
                f"{vals['random']:.7f} | {g / vals['action_attention']:.3f} | "
                f"{g / vals['text_attention']:.3f} | {g / vals['vl_semantic_attention']:.3f} | "
                f"{g / vals['random']:.3f} |"
            )
        lines.append("")
        lines += [
            f"## {title} Paired Win-Rate",
            "| prune | keep | Grad<Action | Grad<Text | Grad<VL-Sem | Grad<Random |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for keep in keeps:
            lines.append(
                f"| {(1.0 - keep) * 100:.0f}% | {keep * 100:.0f}% | {paired(rows, keep, 'gradient', 'action_attention'):.1f}% | "
                f"{paired(rows, keep, 'gradient', 'text_attention'):.1f}% | "
                f"{paired(rows, keep, 'gradient', 'vl_semantic_attention'):.1f}% | "
                f"{paired(rows, keep, 'gradient', 'random'):.1f}% |"
            )
        lines.append("")

    lines += [
        "## V1 vs V2 Gradient",
        "| prune | keep | V1 Gradient MSE | V2 Gradient MSE | V1/V2 | Paired V1<V2 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for keep in keeps:
        v1_g = overall(v1_rows, keep, "gradient")
        v2_g = overall(v2_rows, keep, "gradient")
        lines.append(f"| {(1.0 - keep) * 100:.0f}% | {keep * 100:.0f}% | {v1_g:.7f} | {v2_g:.7f} | {v1_g / v2_g:.3f} | {paired_cross(v1_rows, v2_rows, keep):.1f}% |")
    lines.append("")

    for title, rows in [("V1 Self-Action", v1_rows), ("V2 Expert-Residual", v2_rows)]:
        grouped = bucket(rows)
        lines += [
            f"## {title} Per-Suite Mean MSE",
            "| suite | prune | keep | Gradient | Action | Text | VL Semantic | Random | Grad/Action | Grad/Random |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for suite in args.suites:
            for keep in keeps:
                vals = {}
                for method in METHODS:
                    vals[method] = mean(grouped[(suite, method, keep)])
                g = vals["gradient"]
                lines.append(
                    f"| {suite} | {(1.0 - keep) * 100:.0f}% | {keep * 100:.0f}% | {g:.7f} | {vals['action_attention']:.7f} | "
                    f"{vals['text_attention']:.7f} | {vals['vl_semantic_attention']:.7f} | "
                    f"{vals['random']:.7f} | {g / vals['action_attention']:.3f} | {g / vals['random']:.3f} |"
                )
        lines.append("")

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_md}")
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
