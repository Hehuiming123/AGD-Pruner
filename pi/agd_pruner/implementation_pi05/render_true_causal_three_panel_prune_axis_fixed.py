#!/usr/bin/env python3
"""Render the paper motivation three-panel chart with fixed paper values.

This keeps the compact original-format layout from
render_true_causal_three_panel.py while using pruning-ratio x-axis labels and
the manually confirmed PI0.5 ratios.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("..")

PALETTE = {
    "gradient": "#b7dceb",
    "action_attention": "#fee6a3",
    "text_attention": "#bfe6cf",
    "random": "#f6c6d8",
}

METHODS = [
    ("gradient", "Ours"),
    ("action_attention", "Action Attn"),
    ("text_attention", "Text Attn"),
    ("random", "Random"),
]

PANELS = [
    (
        "(a) Qwen3-VL",
        {
            "gradient": [1.0, 1.0, 1.0, 1.0],
            "action_attention": [4.0, 5.4, 8.6, 4.2],
            "text_attention": [2.7, 4.5, 3.9, 3.4],
            "random": [125.0, 345.0, 572.0, 737.0],
        },
    ),
    (
        "(b) OpenVLA-OFT",
        {
            "gradient": [1.0, 1.0, 1.0, 1.0],
            "action_attention": [2.3, 2.6, 3.1, 4.7],
            "text_attention": [2.0, 1.9, 2.0, 2.6],
            "random": [15.0, 20.8, 28.1, 55.5],
        },
    ),
    (
        "(c) π0.5",
        {
            "gradient": [1.0, 1.0, 1.0, 1.0],
            "action_attention": [1.21, 2.16, 2.87, 3.21],
            "text_attention": [1.89, 2.13, 2.60, 3.07],
            "random": [57.09, 53.12, 37.39, 33.08],
        },
    ),
]

X_LABELS = ["30% prune", "50% prune", "70% prune", "90% prune"]


def _ratio_text(value: float) -> str:
    return f"{value:.0f}x" if value >= 100 else f"{value:.1f}x"


def render(out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 3.8), sharey=False)
    width = 0.78 / len(METHODS)

    for ax, (panel_label, values_by_method) in zip(axes, PANELS, strict=True):
        x = np.arange(len(X_LABELS))
        max_value = 1.0
        for index, (method, display) in enumerate(METHODS):
            values = values_by_method[method]
            max_value = max(max_value, *values)
            offset = (index - (len(METHODS) - 1) / 2) * width
            bars = ax.bar(
                x + offset,
                values,
                width=width,
                color=PALETTE[method],
                edgecolor="none",
                label=display,
            )
            for bar, item in zip(bars, values, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    item * (1.13 if item < 10 else 1.07),
                    _ratio_text(item),
                    ha="center",
                    va="bottom",
                    fontsize=6.7,
                )

        ax.set_yscale("log")
        ax.set_ylim(0.75, max(12.0, max_value * 1.55))
        ax.set_xticks(x)
        ax.set_xticklabels(X_LABELS, fontsize=10)
        ax.tick_params(axis="y", labelsize=10)
        ax.grid(True, axis="y", which="both", alpha=0.22)
        ax.text(0.02, 0.96, panel_label, transform=ax.transAxes, ha="left", va="top", fontsize=12)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)

    axes[0].set_ylabel("MSE ratio vs Ours (log)", fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.085),
        fontsize=11.0,
    )
    fig.tight_layout(rect=[0, 0.16, 1, 1.0], w_pad=2.2)
    fig.savefig(out_path.with_suffix(".png"), dpi=300)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    out = ROOT / "core_ratio_three_panel_prune_axis"
    render(out)
    print(f"Saved -> {out}.png / {out}.pdf")


if __name__ == "__main__":
    main()
