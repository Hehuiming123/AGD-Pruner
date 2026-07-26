#!/usr/bin/env python3
"""Build motivation figures comparing V1 self-action and V3 mixed labels."""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_LABELS = {
    "v1_gradient": "V1 Self-Action",
    "v3_gradient": "V3 Mixed Label",
    "action_attention": "Action Attention",
    "text_attention": "Text Attention",
    "vl_semantic_attention": "VL Semantic",
    "random": "Random",
}

METHOD_COLORS = {
    "v1_gradient": "#4393c3",
    "v3_gradient": "#2166ac",
    "action_attention": "#8a8f98",
    "text_attention": "#a6a6a6",
    "vl_semantic_attention": "#d95f02",
    "random": "#bdbdbd",
}

METHOD_ORDER = [
    "v3_gradient",
    "v1_gradient",
    "action_attention",
    "text_attention",
    "vl_semantic_attention",
    "random",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--v1_overall_csv", default="outputs/motivation_baseline_comparison_20260616/v1_offline_mse_overall.csv")
    p.add_argument("--v1_by_suite_csv", default="outputs/motivation_baseline_comparison_20260616/v1_offline_mse_by_suite.csv")
    p.add_argument("--v3_summary_json", required=True)
    p.add_argument("--output_dir", default="outputs/motivation_v3_mixed_baseline_comparison_20260617")
    return p.parse_args()


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_v1(overall_csv: Path, by_suite_csv: Path) -> tuple[list[dict], list[dict]]:
    overall = []
    suite_rows = []
    for row in read_csv_rows(overall_csv):
        method = row["method"]
        out_method = "v1_gradient" if method == "gradient" else method
        overall.append(
            {
                "scope": "overall",
                "method": out_method,
                "method_label": METHOD_LABELS.get(out_method, row.get("method_label", out_method)),
                "keep_ratio": float(row["keep_ratio"]),
                "prune_ratio": float(row["prune_ratio"]),
                "n": int(float(row["n"])),
                "mse_mean": float(row["mse_mean"]),
                "mse_median": float(row["mse_median"]),
                "mse_p90": float(row["mse_p90"]),
                "source": "v1_self_action",
            }
        )
    for row in read_csv_rows(by_suite_csv):
        method = row["method"]
        out_method = "v1_gradient" if method == "gradient" else method
        suite_rows.append(
            {
                "scope": row["scope"],
                "method": out_method,
                "method_label": METHOD_LABELS.get(out_method, row.get("method_label", out_method)),
                "keep_ratio": float(row["keep_ratio"]),
                "prune_ratio": float(row["prune_ratio"]),
                "n": int(float(row["n"])),
                "mse_mean": float(row["mse_mean"]),
                "mse_median": float(row["mse_median"]),
                "mse_p90": float(row["mse_p90"]),
                "source": "v1_self_action",
            }
        )
    return overall, suite_rows


def parse_summary_key(key: str) -> tuple[str, str, float]:
    parts = key.split("/")
    if len(parts) != 3:
        raise ValueError(key)
    m = re.search(r"keep_([0-9.]+)", parts[2])
    if not m:
        raise ValueError(key)
    return parts[0], parts[1], float(m.group(1))


def load_v3(summary_json: Path) -> tuple[list[dict], list[dict]]:
    obj = json.loads(summary_json.read_text(encoding="utf-8"))
    suite_rows = []
    for key, val in obj.get("summary", {}).items():
        suite, method, keep = parse_summary_key(key)
        if method == "full":
            continue
        out_method = "v3_gradient" if method == "gradient" else method
        suite_rows.append(
            {
                "scope": suite,
                "method": out_method,
                "method_label": METHOD_LABELS.get(out_method, out_method),
                "keep_ratio": keep,
                "prune_ratio": 1.0 - keep,
                "n": int(val.get("n", 0)),
                "mse_mean": float(val["mse"]),
                "mse_median": float("nan"),
                "mse_p90": float("nan"),
                "source": "v3_mixed_label",
            }
        )
    grouped = defaultdict(list)
    for row in suite_rows:
        grouped[(row["method"], row["keep_ratio"])].append(row)
    overall = []
    for (method, keep), vals in sorted(grouped.items()):
        n = sum(v["n"] for v in vals)
        mse = sum(v["mse_mean"] * v["n"] for v in vals) / max(1, n)
        overall.append(
            {
                "scope": "overall",
                "method": method,
                "method_label": METHOD_LABELS.get(method, method),
                "keep_ratio": keep,
                "prune_ratio": 1.0 - keep,
                "n": n,
                "mse_mean": mse,
                "mse_median": float("nan"),
                "mse_p90": float("nan"),
                "source": "v3_mixed_label",
            }
        )
    return overall, suite_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    cols = ["scope", "method", "method_label", "keep_ratio", "prune_ratio", "n", "mse_mean", "mse_median", "mse_p90", "source"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in cols})


def row_map(rows: list[dict], keep: float) -> dict[str, dict]:
    return {r["method"]: r for r in rows if abs(float(r["keep_ratio"]) - keep) < 1e-6}


def plot_lines(overall: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for method in METHOD_ORDER:
        vals = sorted([r for r in overall if r["method"] == method], key=lambda r: r["keep_ratio"], reverse=True)
        if not vals:
            continue
        ax.plot(
            [v["keep_ratio"] for v in vals],
            [v["mse_mean"] for v in vals],
            marker="o",
            linewidth=2.8 if method == "v3_gradient" else 2.0,
            color=METHOD_COLORS.get(method),
            label=METHOD_LABELS.get(method, method),
        )
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Keep ratio")
    ax.set_ylabel("Action chunk MSE vs full OpenVLA-OFT (log)")
    ax.set_title("Same-budget offline action MSE")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def plot_bar(overall: list[dict], keep: float, path: Path) -> None:
    m = row_map(overall, keep)
    methods = [x for x in METHOD_ORDER if x in m]
    vals = [m[x]["mse_mean"] for x in methods]
    labels = [METHOD_LABELS[x] for x in methods]
    best = min(vals)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    bars = ax.bar(labels, vals, color=[METHOD_COLORS[x] for x in methods], width=0.64)
    ax.set_yscale("log")
    ax.set_ylabel("Action chunk MSE vs full OpenVLA-OFT (log)")
    ax.set_title(f"Same pruning budget: {1.0 - keep:.0%} pruned / {keep:.0%} kept")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.tick_params(axis="x", rotation=18)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val / best:.1f}x", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def build_ratio_rows(overall: list[dict]) -> list[dict]:
    out = []
    for keep in sorted({float(r["keep_ratio"]) for r in overall}, reverse=True):
        m = row_map(overall, keep)
        if "v3_gradient" not in m:
            continue
        base = m["v3_gradient"]["mse_mean"]
        for method in METHOD_ORDER:
            if method == "v3_gradient" or method not in m:
                continue
            out.append(
                {
                    "keep_ratio": keep,
                    "prune_ratio": 1.0 - keep,
                    "baseline": method,
                    "baseline_label": METHOD_LABELS.get(method, method),
                    "ratio_vs_v3_mixed": m[method]["mse_mean"] / max(base, 1e-12),
                }
            )
    return out


def write_ratio_csv(path: Path, rows: list[dict]) -> None:
    cols = ["keep_ratio", "prune_ratio", "baseline", "baseline_label", "ratio_vs_v3_mixed"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_report(out_dir: Path, overall: list[dict], ratio_rows: list[dict], v3_summary: Path) -> None:
    lines = [
        "# V3 Mixed-Label Motivation Comparison",
        "",
        f"V3 source: `{v3_summary}`",
        "",
        "Each method keeps the same visual-token budget and measures action-chunk MSE against full OpenVLA-OFT.",
        "",
        "## Overall MSE",
        "",
        "| Keep | Prune | V3 Mixed | V1 Self-Action | Action Attention | Text Attention | VL Semantic | Random |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for keep in [0.9, 0.8, 0.7, 0.5, 0.3]:
        m = row_map(overall, keep)
        if not m:
            continue
        def val(method: str) -> str:
            return f"{m[method]['mse_mean']:.6g}" if method in m else "-"
        lines.append(
            f"| {keep:.0%} | {1-keep:.0%} | {val('v3_gradient')} | {val('v1_gradient')} | {val('action_attention')} | {val('text_attention')} | {val('vl_semantic_attention')} | {val('random')} |"
        )
    lines += [
        "",
        "## Ratios vs V3 Mixed",
        "",
        "| Keep | Baseline | MSE / V3 mixed |",
        "|---:|---|---:|",
    ]
    for row in ratio_rows:
        lines.append(f"| {row['keep_ratio']:.0%} | {row['baseline_label']} | {row['ratio_vs_v3_mixed']:.2f}x |")
    lines += [
        "",
        "## Figures",
        "",
        "- `figures/offline_mse_vs_keep.png`",
        "- `figures/offline_mse_bar_prune70.png`",
        "- `figures/offline_mse_bar_prune50.png`",
        "- `figures/offline_mse_bar_prune30.png`",
    ]
    (out_dir / "v3_mixed_motivation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_html(out_dir: Path) -> None:
    parts = ["<html><body><h1>V3 Mixed-Label Motivation Comparison</h1>"]
    for fig in sorted((out_dir / "figures").glob("*.png")):
        parts.append(f"<h2>{html.escape(fig.name)}</h2><img src='{html.escape(str(fig.relative_to(out_dir)))}' width='960'>")
    parts.append("</body></html>")
    (out_dir / "index.html").write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    v1_overall, v1_suite = load_v1(Path(args.v1_overall_csv), Path(args.v1_by_suite_csv))
    v3_overall, v3_suite = load_v3(Path(args.v3_summary_json))
    overall = sorted(v1_overall + v3_overall, key=lambda r: (r["keep_ratio"], r["method"]))
    suite_rows = sorted(v1_suite + v3_suite, key=lambda r: (r["scope"], r["keep_ratio"], r["method"]))
    write_csv(out_dir / "mixed_vs_baselines_overall.csv", overall)
    write_csv(out_dir / "mixed_vs_baselines_by_suite.csv", suite_rows)
    ratio_rows = build_ratio_rows(overall)
    write_ratio_csv(out_dir / "mixed_vs_baselines_ratios.csv", ratio_rows)
    plot_lines(overall, fig_dir / "offline_mse_vs_keep.png")
    for keep, name in [(0.3, "prune70"), (0.5, "prune50"), (0.7, "prune30"), (0.9, "prune10")]:
        if row_map(overall, keep):
            plot_bar(overall, keep, fig_dir / f"offline_mse_bar_{name}.png")
    write_report(out_dir, overall, ratio_rows, Path(args.v3_summary_json))
    write_html(out_dir)
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    main()
