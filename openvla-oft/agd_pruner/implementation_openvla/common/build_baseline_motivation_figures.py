#!/usr/bin/env python3
"""Build baseline-facing motivation figures from existing OpenVLA-OFT results."""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


METHOD_LABELS = {
    "gradient": "Action-Causal",
    "action_attention": "Action Attention",
    "text_attention": "Text Attention",
    "vl_semantic_attention": "VL Semantic",
    "random": "Random",
}
METHOD_ORDER = ["gradient", "action_attention", "text_attention", "vl_semantic_attention", "random"]
METHOD_COLORS = {
    "gradient": "#2166ac",
    "action_attention": "#8a8f98",
    "text_attention": "#a6a6a6",
    "vl_semantic_attention": "#d95f02",
    "random": "#bdbdbd",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--oracle_root", default="outputs/openvla_oft_oracle_prune_10_30_50_70")
    p.add_argument("--version", choices=["v1", "v2"], default="v1")
    p.add_argument("--output_dir", default="outputs/motivation_baseline_comparison_20260616")
    p.add_argument(
        "--online_csv",
        default="../docs/OpenVLA_OFT_Pruning_Best_and_Baseline_Comparison_2026_06_16.csv",
    )
    p.add_argument("--visual_source", default="outputs/action_causal_misalignment_motivation_smoke_v2")
    return p.parse_args()


def load_oracle_rows(root: Path, version: str) -> list[dict]:
    rows = []
    for path in sorted((root / version).glob("*/oracle_details.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("method") in METHOD_LABELS:
                    rows.append(row)
    return rows


def aggregate(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    overall_grouped: dict[tuple[str, float], list[float]] = defaultdict(list)
    suite_grouped: dict[tuple[str, str, float], list[float]] = defaultdict(list)
    for row in rows:
        method = row["method"]
        keep = float(row["requested_keep_ratio"])
        suite = row["suite"]
        mse = float(row["mse"])
        overall_grouped[(method, keep)].append(mse)
        suite_grouped[(suite, method, keep)].append(mse)

    overall = []
    for (method, keep), vals in sorted(overall_grouped.items()):
        overall.append(
            {
                "scope": "overall",
                "method": method,
                "method_label": METHOD_LABELS[method],
                "keep_ratio": keep,
                "prune_ratio": 1.0 - keep,
                "n": len(vals),
                "mse_mean": float(np.mean(vals)),
                "mse_median": float(np.median(vals)),
                "mse_p90": float(np.quantile(vals, 0.90)),
            }
        )
    suite_rows = []
    for (suite, method, keep), vals in sorted(suite_grouped.items()):
        suite_rows.append(
            {
                "scope": suite,
                "method": method,
                "method_label": METHOD_LABELS[method],
                "keep_ratio": keep,
                "prune_ratio": 1.0 - keep,
                "n": len(vals),
                "mse_mean": float(np.mean(vals)),
                "mse_median": float(np.median(vals)),
                "mse_p90": float(np.quantile(vals, 0.90)),
            }
        )
    return overall, suite_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    cols = ["scope", "method", "method_label", "keep_ratio", "prune_ratio", "n", "mse_mean", "mse_median", "mse_p90"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in cols})


def write_win_csv(path: Path, rows: list[dict]) -> None:
    cols = ["keep_ratio", "method", "method_label", "n", "win_rate"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in cols})


def plot_mse_by_keep(overall: list[dict], out_path: Path) -> None:
    by_method = defaultdict(list)
    for row in overall:
        by_method[row["method"]].append(row)
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for method in METHOD_ORDER:
        vals = sorted(by_method[method], key=lambda r: r["keep_ratio"], reverse=True)
        ax.plot(
            [v["keep_ratio"] for v in vals],
            [v["mse_mean"] for v in vals],
            marker="o",
            linewidth=2.5 if method == "gradient" else 2.0,
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Keep ratio")
    ax.set_ylabel("Action chunk MSE vs full OpenVLA-OFT (log)")
    ax.set_title("Same-budget offline action MSE: action-gradient vs saliency baselines")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_mse_bar(overall: list[dict], keep: float, out_path: Path) -> None:
    row_map = {row["method"]: row for row in overall if abs(float(row["keep_ratio"]) - keep) < 1e-6}
    methods = [m for m in METHOD_ORDER if m in row_map]
    labels = [METHOD_LABELS[m] for m in methods]
    vals = [row_map[m]["mse_mean"] for m in methods]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bars = ax.bar(labels, vals, color=[METHOD_COLORS[m] for m in methods], width=0.62)
    ax.set_yscale("log")
    ax.set_ylabel("Action chunk MSE vs full OpenVLA-OFT (log)")
    ax.set_title(f"Same pruning budget: {1.0 - keep:.0%} pruned / {keep:.0%} kept")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.tick_params(axis="x", rotation=18)
    best = min(vals)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val / best:.1f}x", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def paired_win_rates(rows: list[dict]) -> list[dict]:
    by_state: dict[tuple[str, int, float], dict[str, float]] = defaultdict(dict)
    for row in rows:
        method = row["method"]
        if method not in METHOD_LABELS:
            continue
        key = (row["suite"], int(row["state_index"]), float(row["requested_keep_ratio"]))
        by_state[key][method] = float(row["mse"])
    out = []
    for keep in sorted({k[2] for k in by_state}):
        states = [v for k, v in by_state.items() if abs(k[2] - keep) < 1e-6]
        for method in ["action_attention", "text_attention", "vl_semantic_attention", "random"]:
            valid = [v for v in states if "gradient" in v and method in v]
            wins = sum(1 for v in valid if v["gradient"] < v[method])
            out.append(
                {
                    "keep_ratio": keep,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "n": len(valid),
                    "win_rate": float(wins / max(1, len(valid))),
                }
            )
    return out


def plot_win_rates(win_rows: list[dict], keep: float, out_path: Path) -> None:
    rows = [r for r in win_rows if abs(float(r["keep_ratio"]) - keep) < 1e-6]
    labels = [r["method_label"] for r in rows]
    vals = [100.0 * r["win_rate"] for r in rows]
    colors = [METHOD_COLORS[r["method"]] for r in rows]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    bars = ax.bar(labels, vals, color=colors, width=0.62)
    ax.axhline(50, color="#333333", linewidth=1.2, linestyle="--")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Paired win rate of Action-Causal (%)")
    ax.set_title(f"How often action-gradient has lower MSE at keep {keep:.0%}")
    ax.grid(True, axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=18)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def parse_percent(text: str) -> float:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)%", str(text))
    return float(m.group(1)) if m else float("nan")


def plot_online_success(csv_path: Path, prune: str, out_path: Path) -> bool:
    if not csv_path.exists():
        return False
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("Prune") != prune or row.get("Status") != "complete":
                continue
            method = row.get("Method", "")
            if method == "Full baseline":
                continue
            rate = parse_percent(row.get("Overall", ""))
            if np.isfinite(rate):
                rows.append((method, rate))
    order = {"Ours": 0, "VLA-IAP": 1, "VLA-ADP": 2, "SpecPrune-VLA": 3, "VLA-Pruner": 4, "VLA-Cache": 5, "FastV": 6}
    rows = sorted(rows, key=lambda x: order.get(x[0], 99))
    if not rows:
        return False
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = ["#2166ac" if label == "Ours" else "#8a8f98" for label in labels]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bars = ax.bar(labels, vals, color=colors, width=0.62)
    ax.set_ylim(max(0, min(vals) - 8), min(100, max(vals) + 5))
    ax.set_ylabel("Success rate (%)")
    ax.set_title(f"Closed-loop LIBERO success: {prune} visual tokens pruned")
    ax.grid(True, axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=22)
    ours = vals[labels.index("Ours")] if "Ours" in labels else max(vals)
    for bar, label, val in zip(bars, labels, vals):
        text = f"{val:.1f}%"
        if label != "Ours":
            text += f"\n{val - ours:+.1f} pp"
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.45, text, ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return True


def copy_visuals(src: Path, out_dir: Path) -> list[Path]:
    copied = []
    dst = out_dir / "baseline_visual_examples"
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted((src / "figures").glob("*.png"))[:12]:
        target = dst / path.name
        shutil.copy2(path, target)
        copied.append(target)
    overview = src / "action_causal_misalignment_overview.png"
    if overview.exists():
        target = dst / overview.name
        shutil.copy2(overview, target)
        copied.insert(0, target)
    readme = src / "README.md"
    if readme.exists():
        shutil.copy2(readme, dst / "README.md")
    metrics = src / "candidate_metrics.csv"
    if metrics.exists():
        shutil.copy2(metrics, dst / "candidate_metrics.csv")
    return copied


def write_report(out_dir: Path, version: str, overall: list[dict], win_rows: list[dict], copied: list[Path]) -> None:
    def get(method: str, keep: float) -> float:
        return next(r["mse_mean"] for r in overall if r["method"] == method and abs(r["keep_ratio"] - keep) < 1e-6)

    lines = [
        "# Baseline-Facing Motivation Figures",
        "",
        f"Source: `outputs/openvla_oft_oracle_prune_10_30_50_70/{version}`.",
        "",
        "This report uses existing 512-state offline OpenVLA-OFT action-MSE experiments. Each method keeps the same number of visual tokens and measures MSE between the pruned action chunk and the full unpruned action chunk.",
        "",
        "## Overall MSE",
        "",
        "| Keep | Prune | Action-Causal | Action Attention | Text Attention | VL Semantic | Random | VL Semantic / Action-Causal |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for keep in [0.9, 0.7, 0.5, 0.3]:
        vals = {m: get(m, keep) for m in METHOD_ORDER}
        lines.append(
            f"| {keep:.0%} | {1-keep:.0%} | {vals['gradient']:.6g} | {vals['action_attention']:.6g} | {vals['text_attention']:.6g} | {vals['vl_semantic_attention']:.6g} | {vals['random']:.6g} | {vals['vl_semantic_attention']/vals['gradient']:.1f}x |"
        )
    lines += [
        "",
        "## Paired Win Rate at 70% Pruning",
        "",
        "| Compared baseline | Action-Causal lower-MSE win rate |",
        "|---|---:|",
    ]
    for row in [r for r in win_rows if abs(float(r["keep_ratio"]) - 0.3) < 1e-6]:
        lines.append(f"| {row['method_label']} | {100.0 * row['win_rate']:.1f}% |")
    lines += [
        "",
        "## Figures",
        "",
        "- `figures/offline_mse_vs_keep.png`",
        "- `figures/offline_mse_bar_prune70.png`",
        "- `figures/offline_mse_bar_prune50.png`",
        "- `figures/paired_win_rate_prune70.png`",
        "- `figures/online_success_prune90.png`",
        "- `figures/online_success_prune70.png`",
        "",
        "## Visual Examples",
        "",
    ]
    for path in copied:
        lines.append(f"- `{path.relative_to(out_dir)}`")
    (out_dir / "baseline_motivation_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_html(out_dir: Path, copied: list[Path]) -> None:
    parts = ["<html><body><h1>Baseline-Facing Motivation Figures</h1>", "<h2>Quantitative</h2>"]
    for fig in sorted((out_dir / "figures").glob("*.png")):
        parts.append(f"<h3>{html.escape(fig.name)}</h3><img src='{html.escape(str(fig.relative_to(out_dir)))}' width='900'>")
    parts.append("<h2>Visual Examples</h2>")
    for path in copied:
        if path.suffix.lower() == ".png":
            parts.append(f"<h3>{html.escape(path.name)}</h3><img src='{html.escape(str(path.relative_to(out_dir)))}' width='1200'>")
    parts.append("</body></html>")
    (out_dir / "index.html").write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows = load_oracle_rows(Path(args.oracle_root), args.version)
    overall, suite_rows = aggregate(rows)
    write_csv(out_dir / f"{args.version}_offline_mse_overall.csv", overall)
    write_csv(out_dir / f"{args.version}_offline_mse_by_suite.csv", suite_rows)
    win_rows = paired_win_rates(rows)
    write_win_csv(out_dir / f"{args.version}_paired_win_rates.csv", win_rows)
    plot_mse_by_keep(overall, fig_dir / "offline_mse_vs_keep.png")
    plot_mse_bar(overall, 0.3, fig_dir / "offline_mse_bar_prune70.png")
    plot_mse_bar(overall, 0.5, fig_dir / "offline_mse_bar_prune50.png")
    plot_mse_bar(overall, 0.7, fig_dir / "offline_mse_bar_prune30.png")
    plot_win_rates(win_rows, 0.3, fig_dir / "paired_win_rate_prune70.png")
    plot_win_rates(win_rows, 0.5, fig_dir / "paired_win_rate_prune50.png")
    plot_online_success(Path(args.online_csv), "90%", fig_dir / "online_success_prune90.png")
    plot_online_success(Path(args.online_csv), "70%", fig_dir / "online_success_prune70.png")
    copied = copy_visuals(Path(args.visual_source), out_dir)
    write_report(out_dir, args.version, overall, win_rows, copied)
    write_html(out_dir, copied)
    print(f"[done] {out_dir}")
    print(f"[done] report: {out_dir / 'baseline_motivation_report.md'}")
    print(f"[done] index: {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
