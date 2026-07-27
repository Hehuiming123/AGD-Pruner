#!/usr/bin/env python3
"""Build stronger motivation figures from existing Qwen/OpenVLA offline MSE results."""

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
    "gradient": "Action-Causal",
    "gate": "Ours Gate",
    "gate_guarded": "Ours Guarded",
    "action_attention": "Action Attn",
    "text_attention": "Text Attn",
    "vl_semantic_prior": "Text-Vision Semantic Prior",
    "vl_semantic_attention": "VL Semantic",
    "random": "Random",
}

METHOD_COLORS = {
    "gradient": "#2166ac",
    "gate": "#2166ac",
    "gate_guarded": "#4393c3",
    "action_attention": "#7b7f87",
    "text_attention": "#9b9b9b",
    "vl_semantic_prior": "#b2182b",
    "vl_semantic_attention": "#d95f02",
    "random": "#bdbdbd",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--qwen_summary",
        default="../outputs/oracle_pruning_corrected_v3_with_vl_semantic_attention/"
        "oracle_4suite_512_with_vl_semantic_attention_corrected_summary.csv",
    )
    parser.add_argument(
        "--qwen_prior_summary",
        default="../outputs/oracle_pruning_corrected_v3/"
        "oracle_4suite_512_with_vl_semantic_corrected_summary.csv",
    )
    parser.add_argument(
        "--openvla_active_root",
        default="./outputs/openvla_oft_oracle_prune_10_30_50_70/v1",
    )
    parser.add_argument(
        "--openvla_strong_root",
        default="../archived_results/openvla_oft_obsolete_20260612_081934/"
        "oracle_v1_512_current_official_compare",
    )
    parser.add_argument(
        "--gate_root",
        default="./outputs/causal_pruning_v3mix_pure20_conservative_evidence/"
        "offline_mse/v3mix_pure20_B_allrank_lr5e5_p1024",
    )
    parser.add_argument(
        "--output_dir",
        default="./outputs/motivation_strong_evidence_20260616",
    )
    return parser.parse_args()


def read_qwen_summary(path: Path, source_name: str) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            keep = float(row["keep"])
            for method in [
                "gradient",
                "action_attention",
                "text_attention",
                "vl_semantic_attention",
                "vl_semantic_prior",
                "random",
            ]:
                col = f"{method}_mse"
                if col not in row:
                    continue
                rows.append(
                    {
                        "source": source_name,
                        "scope": "overall",
                        "keep": keep,
                        "prune": 1.0 - keep,
                        "method": method,
                        "mse": float(row[col]),
                        "n": 2048,
                    }
                )
    return rows


def read_oracle_summary_files(root: Path, source_name: str) -> list[dict]:
    rows = []
    for path in sorted(root.glob("*/oracle_summary.json")):
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        summary = data.get("summary", {})
        for key, val in summary.items():
            parts = key.split("/")
            if len(parts) < 3:
                continue
            match = re.search(r"keep_([0-9.]+)", parts[2])
            if not match or "mse" not in val:
                continue
            rows.append(
                {
                    "source": source_name,
                    "scope": parts[0],
                    "keep": float(match.group(1)),
                    "prune": 1.0 - float(match.group(1)),
                    "method": parts[1],
                    "mse": float(val["mse"]),
                    "n": int(val.get("n", 1)),
                    "path": str(path),
                }
            )
    direct = root / "oracle_summary.json"
    if direct.exists():
        with direct.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for key, val in data.get("summary", {}).items():
            parts = key.split("/")
            if len(parts) < 3:
                continue
            match = re.search(r"keep_([0-9.]+)", parts[2])
            if not match or "mse" not in val:
                continue
            rows.append(
                {
                    "source": source_name,
                    "scope": parts[0],
                    "keep": float(match.group(1)),
                    "prune": 1.0 - float(match.group(1)),
                    "method": parts[1],
                    "mse": float(val["mse"]),
                    "n": int(val.get("n", 1)),
                    "path": str(direct),
                }
            )
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["source"], row["keep"], row["method"])].append(row)
    out = []
    for (source, keep, method), vals in sorted(grouped.items()):
        total_n = sum(v["n"] for v in vals)
        mse = sum(v["mse"] * v["n"] for v in vals) / max(1, total_n)
        out.append(
            {
                "source": source,
                "keep": keep,
                "prune": 1.0 - keep,
                "method": method,
                "method_label": METHOD_LABELS.get(method, method),
                "mse": mse,
                "n": total_n,
            }
        )
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    cols = ["source", "keep", "prune", "method", "method_label", "mse", "n"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in cols})


def by_source_keep(rows: list[dict], source: str, keep: float) -> dict[str, dict]:
    return {r["method"]: r for r in rows if r["source"] == source and abs(r["keep"] - keep) < 1e-6}


def plot_mse_bar(rows: list[dict], source: str, keep: float, methods: list[str], path: Path, title: str) -> None:
    row_map = by_source_keep(rows, source, keep)
    methods = [m for m in methods if m in row_map]
    vals = [row_map[m]["mse"] for m in methods]
    labels = [METHOD_LABELS.get(m, m) for m in methods]
    colors = [METHOD_COLORS.get(m, "#999999") for m in methods]
    best = min(vals)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bars = ax.bar(labels, vals, color=colors, width=0.62)
    ax.set_yscale("log")
    ax.set_ylabel("Action chunk MSE vs full policy (log)")
    ax.set_title(title)
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.tick_params(axis="x", rotation=18)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.18, f"{val / best:.1f}x", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def plot_ratio_lines(rows: list[dict], source: str, good: str, bad_methods: list[str], path: Path, title: str) -> list[dict]:
    ratios = []
    keeps = sorted({r["keep"] for r in rows if r["source"] == source}, reverse=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    for bad in bad_methods:
        xs, ys = [], []
        for keep in keeps:
            row_map = by_source_keep(rows, source, keep)
            if good not in row_map or bad not in row_map or row_map[good]["mse"] <= 0:
                continue
            ratio = row_map[bad]["mse"] / row_map[good]["mse"]
            xs.append(keep)
            ys.append(ratio)
            ratios.append(
                {
                    "source": source,
                    "keep": keep,
                    "prune": 1.0 - keep,
                    "good": good,
                    "bad": bad,
                    "ratio_bad_over_good": ratio,
                }
            )
        if xs:
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=2.4 if bad == "vl_semantic_attention" else 2.0,
                label=METHOD_LABELS.get(bad, bad),
                color=METHOD_COLORS.get(bad, None),
            )
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.axhline(5.0, color="#333333", linestyle="--", linewidth=1.1, label="5x")
    ax.set_xlabel("Keep ratio")
    ax.set_ylabel(f"MSE ratio vs {METHOD_LABELS.get(good, good)} (log)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return ratios


def write_ratio_csv(path: Path, rows: list[dict]) -> None:
    cols = ["source", "keep", "prune", "good", "bad", "ratio_bad_over_good"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_saliency_grouped_bars(
    rows: list[dict],
    source: str,
    keeps: list[float],
    methods: list[str],
    path: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(1, len(keeps), figsize=(4.2 * len(keeps), 4.4), sharey=True)
    if len(keeps) == 1:
        axes = [axes]
    for ax, keep in zip(axes, keeps):
        row_map = by_source_keep(rows, source, keep)
        present = [m for m in methods if m in row_map]
        vals = [row_map[m]["mse"] for m in present]
        labels = [METHOD_LABELS.get(m, m) for m in present]
        colors = [METHOD_COLORS.get(m, "#999999") for m in present]
        best = min(vals)
        bars = ax.bar(labels, vals, color=colors, width=0.62)
        ax.set_yscale("log")
        ax.set_title(f"keep {keep:.0%}")
        ax.grid(True, axis="y", which="both", alpha=0.25)
        ax.tick_params(axis="x", rotation=26, labelsize=9)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val * 1.16, f"{val / best:.1f}x", ha="center", fontsize=8)
    axes[0].set_ylabel("Action chunk MSE vs full policy (log)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def write_report(out_dir: Path, rows: list[dict], ratios: list[dict]) -> None:
    def fmt(x: float) -> str:
        return f"{x:.4g}"

    lines = [
        "# Strong Motivation Evidence",
        "",
        "All numbers are read from existing offline oracle/action-MSE results; no new GPU evaluation was launched.",
        "",
        "## Sources",
        "",
        "- Qwen3-VL-OFT corrected attention: `../outputs/oracle_pruning_corrected_v3_with_vl_semantic_attention/`.",
        "- Qwen3-VL-OFT corrected text-vision prior: `../outputs/oracle_pruning_corrected_v3/`.",
        "- OpenVLA-OFT active reproduction: `openvla-oft/outputs/openvla_oft_oracle_prune_10_30_50_70/v1`.",
        "- OpenVLA-OFT strong archived candidate: `archived_results/.../oracle_v1_512_current_official_compare`.",
        "- OpenVLA-OFT gate evidence: `openvla-oft/outputs/causal_pruning_v3mix_pure20_conservative_evidence/offline_mse/v3mix_pure20_B_allrank_lr5e5_p1024`.",
        "",
        "## Saliency Baseline Ratio Highlights",
        "",
        "These are the paper-facing comparisons. Random is intentionally excluded here and kept only in the CSV/appendix figures.",
        "",
    ]
    for source in sorted({r["source"] for r in ratios}):
        source_rows = sorted(
            [r for r in ratios if r["source"] == source and r["bad"] != "random"],
            key=lambda r: (r["keep"], r["bad"]),
        )
        if not source_rows:
            continue
        lines.append(f"### {source}")
        lines.append("| keep | prune | comparison | MSE ratio |")
        lines.append("| --- | --- | --- | --- |")
        for row in source_rows:
            lines.append(
                f"| {row['keep']:.0%} | {row['prune']:.0%} | "
                f"{METHOD_LABELS.get(row['bad'], row['bad'])} / {METHOD_LABELS.get(row['good'], row['good'])} | "
                f"{row['ratio_bad_over_good']:.1f}x |"
            )
        lines.append("")

    lines.extend(
        [
            "## Overall MSE Table",
            "",
            "| source | keep | method | MSE | n |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in sorted(rows, key=lambda r: (r["source"], -r["keep"], r["method"])):
        lines.append(
            f"| {row['source']} | {row['keep']:.0%} | {row['method_label']} | {fmt(row['mse'])} | {row['n']} |"
        )
    (out_dir / "strong_motivation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    cards = []
    for fig in sorted((out_dir / "figures").glob("*.png")):
        cards.append(
            f"<section><h2>{html.escape(fig.stem.replace('_', ' '))}</h2>"
            f"<img src='figures/{html.escape(fig.name)}' /></section>"
        )
    page = (
        "<!doctype html><meta charset='utf-8'><title>Strong Motivation Evidence</title>"
        "<style>body{font-family:Arial,sans-serif;margin:28px;color:#111}"
        "section{margin:0 0 30px}img{max-width:980px;width:100%;border:1px solid #ddd}"
        "a{color:#2166ac}</style><h1>Strong Motivation Evidence</h1>"
        "<p><a href='strong_motivation_report.md'>Markdown report</a> | "
        "<a href='strong_motivation_overall.csv'>Overall CSV</a> | "
        "<a href='strong_motivation_ratios.csv'>Ratio CSV</a></p>"
        + "\n".join(cards)
    )
    (out_dir / "index.html").write_text(page, encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    all_rows.extend(read_qwen_summary(Path(args.qwen_summary), "Qwen3-VL-OFT corrected attention"))
    all_rows.extend(read_qwen_summary(Path(args.qwen_prior_summary), "Qwen3-VL-OFT corrected text-vision prior"))
    all_rows.extend(read_oracle_summary_files(Path(args.openvla_active_root), "OpenVLA-OFT active v1"))
    all_rows.extend(read_oracle_summary_files(Path(args.openvla_strong_root), "OpenVLA-OFT strong candidate"))
    all_rows.extend(read_oracle_summary_files(Path(args.gate_root), "OpenVLA-OFT gate evidence"))
    rows = aggregate(all_rows)

    write_csv(out_dir / "strong_motivation_overall.csv", rows)

    ratios = []
    ratios.extend(
        plot_ratio_lines(
            rows,
            "Qwen3-VL-OFT corrected attention",
            "gradient",
            ["action_attention", "text_attention", "vl_semantic_attention", "random"],
            fig_dir / "qwen_ratio_vs_action_causal.png",
            "Qwen3-VL-OFT: baseline MSE ratio vs action-gradient",
        )
    )
    ratios.extend(
        plot_ratio_lines(
            rows,
            "Qwen3-VL-OFT corrected text-vision prior",
            "gradient",
            ["action_attention", "text_attention", "vl_semantic_prior", "random"],
            fig_dir / "qwen_text_vision_prior_ratio_vs_action_causal.png",
            "Qwen3-VL-OFT: text/vision prior MSE ratio vs action-gradient",
        )
    )
    ratios.extend(
        plot_ratio_lines(
            rows,
            "OpenVLA-OFT active v1",
            "gradient",
            ["action_attention", "text_attention", "vl_semantic_attention", "random"],
            fig_dir / "openvla_active_ratio_vs_action_causal.png",
            "OpenVLA-OFT active: baseline MSE ratio vs action-gradient",
        )
    )
    ratios.extend(
        plot_ratio_lines(
            rows,
            "OpenVLA-OFT strong candidate",
            "gradient",
            ["action_attention", "text_attention", "vl_semantic_attention", "random"],
            fig_dir / "openvla_strong_candidate_ratio_vs_action_causal.png",
            "OpenVLA-OFT strong candidate: baseline MSE ratio vs action-gradient",
        )
    )
    ratios.extend(
        plot_ratio_lines(
            rows,
            "OpenVLA-OFT gate evidence",
            "gate",
            ["random"],
            fig_dir / "openvla_gate_random_ratio.png",
            "OpenVLA-OFT gate: random MSE ratio vs ours",
        )
    )
    write_ratio_csv(out_dir / "strong_motivation_ratios.csv", ratios)

    plot_mse_bar(
        rows,
        "Qwen3-VL-OFT corrected attention",
        0.7,
        ["gradient", "action_attention", "text_attention", "vl_semantic_attention", "random"],
        fig_dir / "qwen_keep70_mse_bar.png",
        "Qwen3-VL-OFT corrected, keep 70% / prune 30%",
    )
    plot_mse_bar(
        rows,
        "Qwen3-VL-OFT corrected text-vision prior",
        0.7,
        ["gradient", "action_attention", "text_attention", "vl_semantic_prior"],
        fig_dir / "qwen_text_vision_prior_keep70_mse_bar.png",
        "Qwen3-VL-OFT text-vision prior, keep 70% / prune 30%",
    )
    saliency_methods = ["gradient", "action_attention", "text_attention", "vl_semantic_attention"]
    plot_saliency_grouped_bars(
        rows,
        "Qwen3-VL-OFT corrected attention",
        [0.9, 0.8, 0.7, 0.5],
        saliency_methods,
        fig_dir / "qwen_saliency_baselines_all_keeps.png",
        "Qwen3-VL-OFT: action/text/VL-attention baselines vs action-gradient",
    )
    plot_saliency_grouped_bars(
        rows,
        "Qwen3-VL-OFT corrected text-vision prior",
        [0.9, 0.8, 0.7, 0.5],
        ["gradient", "action_attention", "text_attention", "vl_semantic_prior"],
        fig_dir / "qwen_text_vision_prior_all_keeps.png",
        "Qwen3-VL-OFT: text-vision semantic prior vs action-gradient",
    )
    plot_saliency_grouped_bars(
        rows,
        "OpenVLA-OFT active v1",
        [0.9, 0.7, 0.5, 0.3],
        saliency_methods,
        fig_dir / "openvla_active_saliency_baselines_all_keeps.png",
        "OpenVLA-OFT active: action/text/VL-attention baselines vs action-gradient",
    )
    plot_mse_bar(
        rows,
        "OpenVLA-OFT active v1",
        0.3,
        ["gradient", "action_attention", "text_attention", "vl_semantic_attention", "random"],
        fig_dir / "openvla_active_keep30_mse_bar.png",
        "OpenVLA-OFT active, keep 30% / prune 70%",
    )
    plot_mse_bar(
        rows,
        "OpenVLA-OFT strong candidate",
        0.3,
        ["gradient", "action_attention", "text_attention", "vl_semantic_attention", "random"],
        fig_dir / "openvla_strong_candidate_keep30_mse_bar.png",
        "OpenVLA-OFT strong candidate, keep 30% / prune 70%",
    )
    plot_mse_bar(
        rows,
        "OpenVLA-OFT gate evidence",
        0.3,
        ["gate", "gate_guarded", "gradient", "random"],
        fig_dir / "openvla_gate_keep30_mse_bar.png",
        "OpenVLA-OFT gate evidence, keep 30% / prune 70%",
    )
    write_report(out_dir, rows, ratios)
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
