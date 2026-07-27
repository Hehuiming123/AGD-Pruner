#!/usr/bin/env python3
"""Paper-facing motivation figures across Qwen3-VL and OpenVLA-OFT evidence."""

from __future__ import annotations

import argparse
import csv
import html
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle
import numpy as np


SOURCE_LABELS = {
    "Qwen3-VL-OFT corrected attention": "Qwen3-VL attention",
    "Qwen3-VL-OFT corrected text-vision prior": "Qwen3-VL text-vision prior",
    "OpenVLA-OFT active v1": "OpenVLA-OFT active",
    "OpenVLA-OFT strong candidate": "OpenVLA-OFT strong",
}

METHOD_LABELS = {
    "gradient": "Ours",
    "action_attention": "Action Attn",
    "text_attention": "Text Attn",
    "vl_semantic_attention": "VL Semantic Attn",
    "vl_semantic_prior": "Text-Vision Prior",
    "random": "Random",
}

METHOD_COLORS = {
    "gradient": "#2166ac",
    "action_attention": "#8a8f98",
    "text_attention": "#a6a6a6",
    "vl_semantic_attention": "#d95f02",
    "vl_semantic_prior": "#b2182b",
    "random": "#bdbdbd",
}

CORE_RATIO_PALETTES = {
    "paper": {
        "gradient": "#b7dceb",
        "action_attention": "#fee6a3",
        "text_attention": "#bfe6cf",
        "random": "#f6c6d8",
    },
    "colorblind": {
        "gradient": "#c6dbef",
        "action_attention": "#fee0b6",
        "text_attention": "#c7e9c0",
        "random": "#d7c8f5",
    },
    "muted": {
        "gradient": "#cfe8f3",
        "action_attention": "#fff0b3",
        "text_attention": "#d8f0d2",
        "random": "#f8d4cf",
    },
    "high_contrast": {
        "gradient": "#b9d9ec",
        "action_attention": "#fdd49e",
        "text_attention": "#b8e3dd",
        "random": "#f4c2d7",
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ratio_csv", default="outputs/motivation_strong_evidence_20260616/strong_motivation_ratios.csv")
    p.add_argument("--overall_csv", default="outputs/motivation_strong_evidence_20260616/strong_motivation_overall.csv")
    p.add_argument("--online_csv", default="../docs/OpenVLA_OFT_Pruning_Best_and_Baseline_Comparison_2026_06_16.csv")
    p.add_argument("--output_dir", default="outputs/motivation_paper_story_20260617")
    return p.parse_args()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in cols})


def plot_ratio_group(
    rows: list[dict],
    source: str,
    methods: list[str],
    out_path: Path,
    title: str,
    *,
    ymax: float | None = None,
) -> None:
    keeps = sorted({float(r["keep"]) for r in rows if r["source"] == source}, reverse=False)
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    width = 0.78 / max(1, len(methods))
    x = np.arange(len(keeps))
    for i, method in enumerate(methods):
        vals = []
        for keep in keeps:
            if method == "gradient":
                vals.append(1.0)
            else:
                match = [
                    r for r in rows
                    if r["source"] == source and r["bad"] == method and abs(float(r["keep"]) - keep) < 1e-6
                ]
                vals.append(float(match[0]["ratio_bad_over_good"]) if match else np.nan)
        offset = (i - (len(methods) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            color=METHOD_COLORS.get(method, "#999999"),
            label=METHOD_LABELS.get(method, method),
        )
        for bar, val in zip(bars, vals):
            if np.isfinite(val):
                text = f"{val:.1f}x" if val < 100 else f"{val:.0f}x"
                ax.text(bar.get_x() + bar.get_width() / 2, val * 1.10, text, ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log")
    if ymax:
        ax.set_ylim(0.8, ymax)
    ax.axhline(1.0, color="#222222", linewidth=1.0)
    ax.axhline(5.0, color="#444444", linewidth=1.0, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k:.0%}\nkeep" for k in keeps])
    ax.set_ylabel("MSE ratio vs Ours (log)")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=260)
    plt.close(fig)


def plot_mse_group(
    rows: list[dict],
    source: str,
    methods: list[str],
    out_path: Path,
    *,
    keep_order: list[float] | None = None,
) -> None:
    keeps = keep_order or sorted({float(r["keep"]) for r in rows if r["source"] == source}, reverse=False)
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    width = 0.78 / max(1, len(methods))
    x = np.arange(len(keeps))
    for i, method in enumerate(methods):
        vals = []
        for keep in keeps:
            match = [
                r for r in rows
                if r["source"] == source and r["method"] == method and abs(float(r["keep"]) - keep) < 1e-6
            ]
            vals.append(float(match[0]["mse"]) if match else np.nan)
        offset = (i - (len(methods) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            color=METHOD_COLORS.get(method, "#999999"),
            label=METHOD_LABELS.get(method, method),
        )
        for bar, val in zip(bars, vals):
            if np.isfinite(val) and val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, val * 1.12, f"{val:.1e}", ha="center", va="bottom", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k:.0%}\nkeep" for k in keeps])
    ax.set_ylabel("Action MSE vs full policy (log)")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=260)
    plt.close(fig)


def plot_cross_model(rows: list[dict], out_path: Path) -> list[dict]:
    selected = [
        ("Qwen3-VL-OFT corrected attention", 0.7, "gradient"),
        ("Qwen3-VL-OFT corrected attention", 0.7, "action_attention"),
        ("Qwen3-VL-OFT corrected attention", 0.7, "text_attention"),
        ("Qwen3-VL-OFT corrected attention", 0.7, "random"),
        ("OpenVLA-OFT active v1", 0.7, "gradient"),
        ("OpenVLA-OFT active v1", 0.7, "action_attention"),
        ("OpenVLA-OFT active v1", 0.7, "text_attention"),
        ("OpenVLA-OFT active v1", 0.7, "random"),
    ]
    out_rows = []
    labels, vals, colors = [], [], []
    for source, keep, method in selected:
        if method == "gradient":
            ratio = 1.0
        else:
            match = [
                r for r in rows
                if r["source"] == source and r["bad"] == method and abs(float(r["keep"]) - keep) < 1e-6
            ]
            if not match:
                continue
            ratio = float(match[0]["ratio_bad_over_good"])
        out_rows.append(
            {
                "source": source,
                "keep": keep,
                "prune": 1.0 - keep,
                "baseline": method,
                "baseline_label": METHOD_LABELS.get(method, method),
                "ratio_vs_action_causal": ratio,
            }
        )
        labels.append(f"{SOURCE_LABELS.get(source, source)}\n{METHOD_LABELS.get(method, method)}")
        vals.append(ratio)
        colors.append(METHOD_COLORS.get(method, "#999999"))
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    bars = ax.bar(labels, vals, color=colors, width=0.66)
    ax.set_yscale("log")
    ax.axhline(1.0, color="#222222", linewidth=1.0)
    ax.axhline(5.0, color="#444444", linewidth=1.0, linestyle="--")
    ax.set_ylabel("MSE ratio vs Ours at 70% keep (log)")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.tick_params(axis="x", labelsize=8)
    for bar, val in zip(bars, vals):
        text = f"{val:.1f}x" if val < 100 else f"{val:.0f}x"
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.12, text, ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=260)
    plt.close(fig)
    return out_rows


def parse_success(text: str) -> float:
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)%", str(text))
    return float(match.group(1)) if match else float("nan")


def load_success_rows(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for row in read_csv(path):
        if row.get("Status") != "complete":
            continue
        rate = parse_success(row.get("Overall", ""))
        if not np.isfinite(rate):
            continue
        prune = float(str(row.get("Prune", "")).replace("%", "")) / 100.0
        rows.append(
            {
                "method": row.get("Method", ""),
                "prune": prune,
                "keep": 1.0 - prune,
                "success_rate": rate,
                "relative_full": parse_success(row.get("Relative Full", "")),
            }
        )
    return rows


def plot_success(rows: list[dict], out_path: Path) -> None:
    methods = ["Ours", "VLA-IAP", "VLA-ADP", "SpecPrune-VLA", "VLA-Pruner", "VLA-Cache", "FastV"]
    method_colors = {
        "Ours": "#1f77b4",
        "VLA-IAP": "#ff7f0e",
        "VLA-ADP": "#2ca02c",
        "SpecPrune-VLA": "#d62728",
        "VLA-Pruner": "#9467bd",
        "VLA-Cache": "#8c564b",
        "FastV": "#7f7f7f",
    }
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    main_rows = [r for r in rows if r["prune"] >= 0.30]
    series: dict[str, list[dict]] = {}
    for method in methods:
        vals = sorted([r for r in main_rows if r["method"] == method], key=lambda r: r["prune"])
        if not vals:
            continue
        series[method] = vals
        ax.plot(
            [100 * r["prune"] for r in vals],
            [r["success_rate"] for r in vals],
            marker="o",
            markersize=6.2,
            linewidth=2.8 if method == "Ours" else 1.9,
            color=method_colors.get(method),
            label=method,
        )
    zoom_rows = [r for vals in series.values() for r in vals if 0.30 <= r["prune"] <= 0.70]
    if zoom_rows:
        zoom_lo = max(93.2, min(r["success_rate"] for r in zoom_rows) - 0.25)
        zoom_hi = min(96.2, max(r["success_rate"] for r in zoom_rows) + 0.25)
        if zoom_hi - zoom_lo < 1.6:
            mid = 0.5 * (zoom_hi + zoom_lo)
            zoom_lo, zoom_hi = mid - 0.8, mid + 0.8

        rect_x0, rect_x1 = 28, 72
        rect_y0, rect_y1 = zoom_lo - 0.05, zoom_hi + 0.05
        ax.add_patch(
            Rectangle(
                (rect_x0, rect_y0),
                rect_x1 - rect_x0,
                rect_y1 - rect_y0,
                fill=False,
                edgecolor="#ff8c00",
                linewidth=1.4,
                linestyle=(0, (6, 4)),
                zorder=5,
            )
        )

        axins = ax.inset_axes([0.12, 0.25, 0.50, 0.54])
        for method, vals in series.items():
            inset_vals = [r for r in vals if 0.30 <= r["prune"] <= 0.70]
            if not inset_vals:
                continue
            axins.plot(
                [100 * r["prune"] for r in inset_vals],
                [r["success_rate"] for r in inset_vals],
                marker="o",
                markersize=4.3,
                linewidth=2.2 if method == "Ours" else 1.4,
                color=method_colors.get(method),
            )
        axins.set_xlim(27, 73)
        axins.set_ylim(zoom_lo, zoom_hi)
        axins.set_xticks([30, 50, 70])
        axins.tick_params(axis="both", labelsize=8.5)
        axins.set_xlabel("Pruning ratio (%)", fontsize=9.5)
        axins.grid(True, alpha=0.28, linestyle="--", linewidth=0.6)
        for spine in axins.spines.values():
            spine.set_edgecolor("#ff8c00")
            spine.set_linewidth(1.1)
        axins.text(
            0.50,
            1.07,
            "Zoom-in: 30% / 50% / 70%",
            transform=axins.transAxes,
            ha="center",
            va="bottom",
            fontsize=10.0,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#e88900", edgecolor="#e88900", alpha=0.95),
            clip_on=False,
        )
        fig.add_artist(
            ConnectionPatch(
                xyA=(rect_x0, rect_y0),
                coordsA=ax.transData,
                xyB=(0.0, 1.0),
                coordsB=axins.transAxes,
                color="#ff8c00",
                linewidth=1.2,
                linestyle=(0, (6, 4)),
            )
        )
        fig.add_artist(
            ConnectionPatch(
                xyA=(rect_x1, rect_y0),
                coordsA=ax.transData,
                xyB=(1.0, 1.0),
                coordsB=axins.transAxes,
                color="#ff8c00",
                linewidth=1.2,
                linestyle=(0, (6, 4)),
            )
        )
    ax.set_xlabel("Pruning ratio (%)", fontsize=14)
    ax.set_ylabel("Closed-loop success rate (%)", fontsize=14)
    ax.set_xticks([30, 50, 70, 90])
    ax.tick_params(axis="both", labelsize=12)
    ax.set_ylim(54, 97.5)
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.6)
    ax.legend(
        frameon=False,
        ncol=4,
        fontsize=10.0,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
        columnspacing=1.0,
        handlelength=1.7,
        handletextpad=0.6,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=260)
    plt.close(fig)


def plot_success_low_prune_zoom(rows: list[dict], out_path: Path) -> None:
    methods = ["Ours", "VLA-IAP", "VLA-ADP", "SpecPrune-VLA", "VLA-Pruner", "VLA-Cache"]
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    vals_all = []
    for method in methods:
        vals = sorted(
            [r for r in rows if r["method"] == method and 0.30 <= r["prune"] <= 0.70],
            key=lambda r: r["prune"],
        )
        if not vals:
            continue
        vals_all.extend([r["success_rate"] for r in vals])
        ax.plot(
            [100 * r["prune"] for r in vals],
            [r["success_rate"] for r in vals],
            marker="o",
            markersize=4.5,
            linewidth=2.4 if method == "Ours" else 1.6,
            label=method,
        )
    if vals_all:
        lo = max(92.8, min(vals_all) - 0.45)
        hi = min(96.4, max(vals_all) + 0.35)
        if hi - lo < 1.8:
            mid = 0.5 * (hi + lo)
            lo, hi = mid - 0.9, mid + 0.9
        ax.set_ylim(lo, hi)
    ax.set_xlim(27, 73)
    ax.set_xticks([30, 50, 70])
    ax.set_xlabel("Pruning ratio (%)")
    ax.set_ylabel("Closed-loop success rate (%)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, ncol=2, fontsize=7.6, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=260)
    plt.close(fig)


def plot_two_panel_core_ratio(rows: list[dict], out_path: Path, palette: dict[str, str] | None = None) -> None:
    panels = [
        {
            "label": "(a) Qwen3-VL",
            "source": "Qwen3-VL-OFT corrected attention",
            "keeps": [0.5, 0.7, 0.8, 0.9],
        },
        {
            "label": "(b) OpenVLA-OFT",
            "source": "OpenVLA-OFT strong candidate",
            "keeps": [0.3, 0.5, 0.7, 0.9],
        },
    ]
    methods = ["gradient", "action_attention", "text_attention", "random"]
    colors = palette or METHOD_COLORS
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), sharey=False)
    width = 0.78 / len(methods)
    for ax, panel in zip(axes, panels):
        keeps = panel["keeps"]
        x = np.arange(len(keeps))
        max_val = 1.0
        for i, method in enumerate(methods):
            vals = []
            for keep in keeps:
                if method == "gradient":
                    val = 1.0
                else:
                    match = [
                        r for r in rows
                        if r["source"] == panel["source"]
                        and r["bad"] == method
                        and abs(float(r["keep"]) - keep) < 1e-6
                    ]
                    val = float(match[0]["ratio_bad_over_good"]) if match else np.nan
                vals.append(val)
                if np.isfinite(val):
                    max_val = max(max_val, val)
            offset = (i - (len(methods) - 1) / 2) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                color=colors.get(method, METHOD_COLORS.get(method, "#999999")),
                label=METHOD_LABELS.get(method, method),
            )
            for bar, val in zip(bars, vals):
                if not np.isfinite(val):
                    continue
                text = f"{val:.1f}x" if val < 100 else f"{val:.0f}x"
                y = val * (1.16 if val < 10 else 1.08)
                ax.text(bar.get_x() + bar.get_width() / 2, y, text, ha="center", va="bottom", fontsize=7)
        ax.set_yscale("log")
        ax.set_ylim(0.75, max(12, max_val * 1.55))
        ax.set_xticks(x)
        ax.set_xticklabels([f"{k:.0%} keep" for k in keeps], fontsize=10)
        ax.tick_params(axis="y", labelsize=10)
        ax.grid(True, axis="y", which="both", alpha=0.22)
        ax.text(0.02, 0.96, panel["label"], transform=ax.transAxes, ha="left", va="top", fontsize=12)
    axes[0].set_ylabel("MSE ratio vs Ours (log)", fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.085), fontsize=11.0)
    fig.tight_layout(rect=[0, 0.16, 1, 1.0], w_pad=2.2)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def write_report(out_dir: Path, qwen_rows: list[dict], cross_rows: list[dict], success_rows: list[dict]) -> None:
    qwen = [r for r in qwen_rows if r["source"] == "Qwen3-VL-OFT corrected attention"]
    lines = [
        "# Paper Motivation Story",
        "",
        "This folder collects paper-facing figures that connect action-gradient token selection to action consistency and task robustness.",
        "",
        "## Qwen3-VL Action MSE",
        "",
        "| keep | prune | Action-Causal MSE | Action Attn | Text Attn | Random |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for keep in [0.5, 0.7, 0.8, 0.9]:
        mse = next(
            float(r["mse"]) for r in read_csv(out_dir / "paper_motivation_overall.csv")
            if r["source"] == "Qwen3-VL-OFT corrected attention" and r["method"] == "gradient" and abs(float(r["keep"]) - keep) < 1e-6
        )
        def ratio(method: str) -> str:
            match = [r for r in qwen if r["bad"] == method and abs(float(r["keep"]) - keep) < 1e-6]
            return f"{float(match[0]['ratio_bad_over_good']):.2f}x worse" if match else "-"
        lines.append(
            f"| {keep:.1f} | {1-keep:.0%} | {mse:.3g} | {ratio('action_attention')} | {ratio('text_attention')} | {ratio('random')} |"
        )
    lines += [
        "",
        "## Cross-Model Ratio Highlights at 70% Keep",
        "",
        "| source | baseline | MSE ratio vs action-gradient |",
        "|---|---|---:|",
    ]
    for row in cross_rows:
        lines.append(f"| {row['source']} | {row['baseline_label']} | {row['ratio_vs_action_causal']:.2f}x |")
    lines += [
        "",
        "## Success-Rate Alignment",
        "",
        "The closed-loop table is method-level, while the action-MSE table is saliency-score-level. We therefore use it as alignment evidence: methods that preserve action consistency under high pruning are expected to maintain more stable task success.",
        "",
        "| method | success at 70% prune | success at 90% prune | drop |",
        "|---|---:|---:|---:|",
    ]
    for method in ["Ours", "VLA-IAP", "VLA-ADP", "SpecPrune-VLA", "VLA-Pruner", "VLA-Cache", "FastV"]:
        r70 = [r for r in success_rows if r["method"] == method and abs(r["prune"] - 0.7) < 1e-6]
        r90 = [r for r in success_rows if r["method"] == method and abs(r["prune"] - 0.9) < 1e-6]
        if not r70 or not r90:
            continue
        drop = r90[0]["success_rate"] - r70[0]["success_rate"]
        lines.append(f"| {method} | {r70[0]['success_rate']:.2f}% | {r90[0]['success_rate']:.2f}% | {drop:+.2f} pp |")
    lines += [
        "",
        "## Action Token Drift",
        "",
        "`action_token_drift = ||h_action_full - h_action_pruned||_2` has been added to the mixed-label MSE evaluator. Once the waiting GPU job starts, its `oracle_details.jsonl` rows will contain both `action_token_drift` and `action_token_drift_mean`.",
        "",
        "## Figures",
        "",
        "- `figures/qwen_attention_ratio.png`",
        "- `figures/core_ratio_two_panel.png`",
        "- `figures/core_ratio_two_panel_colorblind.png`",
        "- `figures/core_ratio_two_panel_high_contrast.png`",
        "- `figures/core_ratio_two_panel_muted.png`",
        "- `figures/core_ratio_two_panel_paper.png`",
        "- `figures/qwen_text_vision_prior_ratio.png`",
        "- `figures/openvla_active_ratio.png`",
        "- `figures/openvla_strong_ratio.png`",
        "- `figures/qwen_attention_mse.png`",
        "- `figures/openvla_strong_mse.png`",
        "- `figures/cross_model_keep70_ratio.png`",
        "- `figures/success_rate_vs_prune.png`",
        "- `figures/success_rate_low_prune_zoom.png`",
    ]
    (out_dir / "paper_motivation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_html(out_dir: Path) -> None:
    parts = ["<html><body><h1>Paper Motivation Story</h1>"]
    for fig in sorted((out_dir / "figures").glob("*.png")):
        parts.append(f"<h2>{html.escape(fig.name)}</h2><img src='{html.escape(str(fig.relative_to(out_dir)))}' width='980'>")
    parts.append("</body></html>")
    (out_dir / "index.html").write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ratio_rows = read_csv(Path(args.ratio_csv))
    overall_rows = read_csv(Path(args.overall_csv))
    write_csv(out_dir / "paper_motivation_ratios.csv", ratio_rows, ["source", "keep", "prune", "good", "bad", "ratio_bad_over_good"])
    write_csv(out_dir / "paper_motivation_overall.csv", overall_rows, ["source", "keep", "prune", "method", "method_label", "mse", "n"])

    plot_ratio_group(
        ratio_rows,
        "Qwen3-VL-OFT corrected attention",
        ["gradient", "action_attention", "text_attention", "vl_semantic_attention", "random"],
        fig_dir / "qwen_attention_ratio.png",
        "Qwen3-VL-OFT: action-gradient vs attention baselines",
    )
    plot_two_panel_core_ratio(ratio_rows, fig_dir / "core_ratio_two_panel.png", CORE_RATIO_PALETTES["paper"])
    for palette_name, palette in CORE_RATIO_PALETTES.items():
        plot_two_panel_core_ratio(ratio_rows, fig_dir / f"core_ratio_two_panel_{palette_name}.png", palette)
    plot_mse_group(
        overall_rows,
        "Qwen3-VL-OFT corrected attention",
        ["gradient", "action_attention", "text_attention", "vl_semantic_attention", "random"],
        fig_dir / "qwen_attention_mse.png",
        keep_order=[0.5, 0.7, 0.8, 0.9],
    )
    plot_ratio_group(
        ratio_rows,
        "Qwen3-VL-OFT corrected text-vision prior",
        ["gradient", "action_attention", "text_attention", "vl_semantic_prior", "random"],
        fig_dir / "qwen_text_vision_prior_ratio.png",
        "Qwen3-VL-OFT: text-vision prior is strongly misaligned",
    )
    plot_ratio_group(
        ratio_rows,
        "OpenVLA-OFT active v1",
        ["gradient", "action_attention", "text_attention", "vl_semantic_attention", "random"],
        fig_dir / "openvla_active_ratio.png",
        "OpenVLA-OFT active v1: same finding under VLA policy",
        ymax=20,
    )
    plot_mse_group(
        overall_rows,
        "OpenVLA-OFT active v1",
        ["gradient", "action_attention", "text_attention", "vl_semantic_attention", "random"],
        fig_dir / "openvla_active_mse.png",
        keep_order=[0.3, 0.5, 0.7, 0.9],
    )
    plot_ratio_group(
        ratio_rows,
        "OpenVLA-OFT strong candidate",
        ["gradient", "action_attention", "text_attention", "vl_semantic_attention", "random"],
        fig_dir / "openvla_strong_ratio.png",
        "OpenVLA-OFT strong candidate",
    )
    plot_mse_group(
        overall_rows,
        "OpenVLA-OFT strong candidate",
        ["gradient", "action_attention", "text_attention", "vl_semantic_attention", "random"],
        fig_dir / "openvla_strong_mse.png",
        keep_order=[0.3, 0.5, 0.7, 0.9],
    )
    cross_rows = plot_cross_model(ratio_rows, fig_dir / "cross_model_keep70_ratio.png")
    write_csv(
        out_dir / "cross_model_keep70_ratio.csv",
        cross_rows,
        ["source", "keep", "prune", "baseline", "baseline_label", "ratio_vs_action_causal"],
    )

    success_rows = load_success_rows(Path(args.online_csv))
    write_csv(out_dir / "online_success_alignment.csv", success_rows, ["method", "prune", "keep", "success_rate", "relative_full"])
    if success_rows:
        plot_success(success_rows, fig_dir / "success_rate_vs_prune.png")
        plot_success_low_prune_zoom(success_rows, fig_dir / "success_rate_low_prune_zoom.png")

    write_report(out_dir, ratio_rows, cross_rows, success_rows)
    write_html(out_dir)
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    main()
