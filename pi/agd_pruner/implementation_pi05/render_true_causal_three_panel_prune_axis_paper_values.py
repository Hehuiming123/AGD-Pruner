#!/usr/bin/env python3
"""Render the paper motivation three-panel chart with fixed paper values.

This script intentionally does not read intermediate experiment summaries.
It preserves the compact layout used by the original paper figure and only
uses the manually confirmed ratios for the 30/50/70/90 pruning-rate axis.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("..")

PALETTE = {
    "ours": "#b7dceb",
    "action": "#fee6a3",
    "text": "#bfe6cf",
    "random": "#f6c6d8",
}

METHODS = [
    ("ours", "Ours"),
    ("action", "Action Attn"),
    ("text", "Text Attn"),
    ("random", "Random"),
]

PANELS = [
    (
        "(a) Qwen3-VL",
        {
            "ours": [1.0, 1.0, 1.0, 1.0],
            "action": [4.0, 5.4, 8.6, 4.2],
            "text": [2.7, 4.5, 3.9, 3.4],
            "random": [125.0, 345.0, 572.0, 737.0],
        },
        1200.0,
    ),
    (
        "(b) OpenVLA-OFT",
        {
            "ours": [1.0, 1.0, 1.0, 1.0],
            "action": [2.3, 2.6, 3.1, 4.7],
            "text": [2.0, 1.9, 2.0, 2.6],
            "random": [15.0, 20.8, 28.1, 55.5],
        },
        90.0,
    ),
    (
        "(c) π0.5",
        {
            "ours": [1.0, 1.0, 1.0, 1.0],
            "action": [1.21, 2.16, 2.87, 3.21],
            "text": [1.89, 2.13, 2.60, 3.07],
            "random": [57.09, 53.12, 37.39, 33.08],
        },
        180.0,
    ),
]

X_LABELS = ["30% prune", "50% prune", "70% prune", "90% prune"]


def _ratio_text(value: float) -> str:
    return f"{value:.0f}x" if value >= 100 else f"{value:.1f}x"


def render(out_stem: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 3.65), sharey=False)
    width = 0.18
    offsets = {
        "ours": -1.5 * width,
        "action": -0.5 * width,
        "text": 0.5 * width,
        "random": 1.5 * width,
    }

    for ax, (panel_label, values_by_method, ymax) in zip(axes, PANELS, strict=True):
        x = np.arange(len(X_LABELS))
        for method, display in METHODS:
            values = values_by_method[method]
            bars = ax.bar(
                x + offsets[method],
                values,
                width=width,
                color=PALETTE[method],
                edgecolor="none",
                label=display,
            )
            for bar, value in zip(bars, values, strict=True):
                text_y = value * (1.08 if value < 20 else 1.045)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    text_y,
                    _ratio_text(value),
                    ha="center",
                    va="bottom",
                    fontsize=8.4,
                )

        ax.set_yscale("log")
        ax.set_ylim(0.75, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(X_LABELS, fontsize=12)
        ax.tick_params(axis="y", labelsize=12)
        ax.grid(True, axis="y", which="both", alpha=0.22, linewidth=0.8)
        ax.text(0.02, 0.96, panel_label, transform=ax.transAxes, ha="left", va="top", fontsize=15)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)

    axes[0].set_ylabel("MSE ratio vs Ours (log)", fontsize=14)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=13,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.subplots_adjust(left=0.06, right=0.995, top=0.965, bottom=0.245, wspace=0.22)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    out_stem = ROOT / "core_ratio_three_panel_prune_axis_paper_values"
    render(out_stem)
    print(f"Saved -> {out_stem}.png")
    print(f"Saved -> {out_stem}.pdf")


if __name__ == "__main__":
    main()
