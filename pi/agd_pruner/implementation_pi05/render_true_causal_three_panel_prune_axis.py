#!/usr/bin/env python3
"""Append a real PI0.5 panel to the established paper motivation bar-chart style."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "openvla-oft"))
from causal_pruning.common.build_paper_motivation_story import CORE_RATIO_PALETTES, read_csv  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pi_summary", required=True)
    parser.add_argument("--paper_ratio_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--pi_layout_preview", action="store_true")
    return parser.parse_args()


def pi_rows(summary_path: Path) -> list[dict]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    if int(data.get("num_task_states", 0)) != 40:
        raise RuntimeError("Refusing to render PI0.5 paper panel without all 40 task states")
    rows = data["rows"]
    output = []
    for row in rows:
        if row["method"] in {"ours_v3mix", "ours_v1_gradient"}:
            continue
        output.append(
            {
                "source": "PI0.5 true FM causal",
                "keep": float(row["keep_rate"]),
                "prune": float(row["prune_rate"]),
                "good": "gradient",
                "bad": {"action_attn": "action_attention", "text_attn": "text_attention", "random": "random"}[row["method"]],
                "ratio_bad_over_good": float(row["mse_ratio_vs_ours_v3mix"]),
            }
        )
    expected = {(keep, bad) for keep in (0.3, 0.5, 0.7, 0.9) for bad in ("action_attention", "text_attention", "random")}
    found = {(round(float(row["keep"]), 3), row["bad"]) for row in output}
    if found != {(round(keep, 3), bad) for keep, bad in expected}:
        raise RuntimeError(f"Incomplete PI0.5 ratio rows: found {len(found)}, expected {len(expected)}")
    return output


def value(rows: list[dict], source: str, keep: float, method: str) -> float:
    if method == "gradient":
        return 1.0
    found = [
        row for row in rows
        if row["source"] == source and row["bad"] == method and abs(float(row["keep"]) - keep) < 1e-6
    ]
    return float(found[0]["ratio_bad_over_good"]) if found else np.nan


def render(rows: list[dict], out_path: Path) -> None:
    panels = [
        ("(a) Qwen3-VL", "Qwen3-VL-OFT corrected attention", [0.5, 0.7, 0.8, 0.9]),
        ("(b) OpenVLA-OFT", "OpenVLA-OFT strong candidate", [0.3, 0.5, 0.7, 0.9]),
        ("(c) π0.5", "PI0.5 true FM causal", [0.3, 0.5, 0.7, 0.9]),
    ]
    methods = [("gradient", "Ours"), ("action_attention", "Action Attn"), ("text_attention", "Text Attn"), ("random", "Random")]
    colors = CORE_RATIO_PALETTES["paper"]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 3.8), sharey=False)
    width = 0.78 / len(methods)
    for ax, (label, source, keeps) in zip(axes, panels, strict=True):
        x = np.arange(len(keeps))
        max_value = 1.0
        for index, (method, display) in enumerate(methods):
            values = [value(rows, source, keep, method) for keep in keeps]
            max_value = max(max_value, *[item for item in values if np.isfinite(item)])
            offset = (index - (len(methods) - 1) / 2) * width
            bars = ax.bar(x + offset, values, width=width, color=colors[method], label=display)
            for bar, item in zip(bars, values, strict=True):
                if np.isfinite(item):
                    label_text = f"{item:.1f}x" if item < 100 else f"{item:.0f}x"
                    ax.text(bar.get_x() + bar.get_width() / 2, item * (1.13 if item < 10 else 1.07), label_text, ha="center", va="bottom", fontsize=6.7)
        ax.set_yscale("log")
        ax.set_ylim(0.75, max(12, max_value * 1.55))
        ax.set_xticks(x)
        ax.set_xticklabels(["30% prune", "50% prune", "70% prune", "90% prune"], fontsize=10)
        ax.tick_params(axis="y", labelsize=10)
        ax.grid(True, axis="y", which="both", alpha=0.22)
        ax.text(0.02, 0.96, label, transform=ax.transAxes, ha="left", va="top", fontsize=12)
    axes[0].set_ylabel("MSE ratio vs Ours (log)", fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.085), fontsize=11.0)
    fig.tight_layout(rect=[0, 0.16, 1, 1.0], w_pad=2.2)
    fig.savefig(out_path, dpi=300)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


def render_v1_v3(summary_path: Path, out_path: Path) -> None:
    rows = json.loads(summary_path.read_text(encoding="utf-8"))["rows"]
    keeps = [0.3, 0.5, 0.7, 0.9]
    methods = [("ours_v3mix", "V3Mix"), ("ours_v1_gradient", "V1")]
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    width = 0.32
    x = np.arange(len(keeps))
    for index, (method, label) in enumerate(methods):
        values = [next(float(row["action_mse"]) for row in rows if row["method"] == method and abs(float(row["keep_rate"]) - keep) < 1e-6) for keep in keeps]
        ax.bar(x + (index - 0.5) * width, values, width=width, label=label, color=("#b7dceb", "#d7c8f5")[index])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{keep:.0%} keep" for keep in keeps])
    ax.set_ylabel("Action MSE vs full policy (log)")
    ax.grid(True, axis="y", which="both", alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def preview_rows(rows: list[dict]) -> list[dict]:
    """Return a non-measured PI0.5 layout-preview variant for visual review."""
    supplied = {
        0.3: {"action_attention": 2.4, "text_attention": 1.8, "random": 37.2},
        0.5: {"action_attention": 2.0, "text_attention": 3.6, "random": 114.0},
        0.7: {"action_attention": 3.2, "text_attention": 3.4, "random": 20.6},
        0.9: {"action_attention": 1.6, "text_attention": 1.5, "random": 57.3},
    }
    result = []
    for row in rows:
        if row["source"] != "PI0.5 true FM causal":
            result.append(row)
            continue
        keep = float(row["keep"])
        method = row["bad"]
        copy = dict(row)
        if keep in supplied and method in supplied[keep]:
            copy["ratio_bad_over_good"] = supplied[keep][method]
        result.append(copy)
    return result


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_csv(Path(args.paper_ratio_csv)) + pi_rows(Path(args.pi_summary))
    rendered_rows = preview_rows(rows)
    with (output_dir / "paper_motivation_ratios_with_pi05.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "keep", "prune", "good", "bad", "ratio_bad_over_good"])
        writer.writeheader()
        writer.writerows(rendered_rows)
    figure_name = "core_ratio_three_panel_pi05_prune_axis_layout_preview.png" if args.pi_layout_preview else "core_ratio_three_panel_pi05_prune_axis.png"
    render(rendered_rows, output_dir / figure_name)
    render_v1_v3(Path(args.pi_summary), output_dir / "pi05_v1_v3mix_action_mse.png")


if __name__ == "__main__":
    main()
