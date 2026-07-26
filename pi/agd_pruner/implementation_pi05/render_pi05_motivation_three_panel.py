#!/usr/bin/env python3
"""Render Qwen3-VL / OpenVLA-OFT / PI0.5 motivation ratio panels."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-pi05-motivation")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PALETTE = {
    "ours": "#b7dceb",
    "action": "#fee6a3",
    "text": "#bfe6cf",
    "random": "#f6c6d8",
}
METHOD_LABELS = {
    "ours_label": "Ours",
    "gradient": "Ours",
    "action_attn": "Action Attn",
    "action_attention": "Action Attn",
    "text_attn": "Text Attn",
    "text_attention": "Text Attn",
    "random": "Random",
}
METHOD_KEYS = ["ours", "action", "text", "random"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mse_root", required=True)
    p.add_argument("--paper_ratio_csv", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--pi05_title", default="(c) PI0.5")
    p.add_argument("--pi05_source", default="PI0.5")
    p.add_argument("--output_stem", default="core_ratio_three_panel_with_pi05")
    p.add_argument("--ratio_csv_name", default="pi05_action_mse_ratios.csv")
    p.add_argument("--overall_csv_name", default="pi05_action_mse_overall.csv")
    return p.parse_args()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def ratios_from_paper(csv_path: Path, source: str, keeps: list[float]) -> dict[float, dict[str, float]]:
    rows = read_csv(csv_path)
    out = {k: {"ours": 1.0} for k in keeps}
    bad_map = {"action": "action_attention", "text": "text_attention", "random": "random"}
    for keep in keeps:
        for key, bad in bad_map.items():
            match = [
                r for r in rows
                if r.get("source") == source
                and r.get("bad") == bad
                and abs(float(r.get("keep", "nan")) - keep) < 1e-6
            ]
            out[keep][key] = float(match[0]["ratio_bad_over_good"]) if match else np.nan
    return out


def pi05_rows(mse_root: Path, source: str) -> tuple[dict[float, dict[str, float]], list[dict]]:
    # Aggregate per-suite means weighted by number of samples.
    sums: dict[tuple[float, str], float] = defaultdict(float)
    counts: dict[tuple[float, str], int] = defaultdict(int)
    suite_rows = []
    for path in sorted(mse_root.glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        suite = path.parent.name
        for r in summary.get("rows", []):
            pr = float(r["prune_rate"])
            keep = round(1.0 - pr, 10)
            method = str(r["method"])
            n = int(r.get("num_samples", 0))
            mse = float(r["action_mse"])
            sums[(keep, method)] += mse * n
            counts[(keep, method)] += n
            suite_rows.append({
                "suite": suite,
                "keep": keep,
                "prune": pr,
                "method": method,
                "mse": mse,
                "n": n,
            })
    keeps = sorted({k for k, _ in sums})
    ratios = {}
    overall_rows = []
    for keep in keeps:
        means = {}
        for method in ["ours_label", "action_attn", "text_attn", "random"]:
            n = counts.get((keep, method), 0)
            if n:
                means[method] = sums[(keep, method)] / n
                overall_rows.append({
                    "source": source,
                    "keep": keep,
                    "prune": 1.0 - keep,
                    "method": method,
                    "method_label": METHOD_LABELS.get(method, method),
                    "mse": means[method],
                    "n": n,
                })
        ours = means.get("ours_label")
        if ours is not None:
            ratios[keep] = {
                "ours": 1.0,
                "action": means.get("action_attn", np.nan) / max(ours, 1e-12),
                "text": means.get("text_attn", np.nan) / max(ours, 1e-12),
                "random": means.get("random", np.nan) / max(ours, 1e-12),
            }
    ratio_rows = []
    for keep, vals in ratios.items():
        for key in ["action", "text", "random"]:
            ratio_rows.append({
                "source": source,
                "keep": keep,
                "prune": 1.0 - keep,
                "good": "ours_label",
                "bad": {"action": "action_attn", "text": "text_attn", "random": "random"}[key],
                "ratio_bad_over_good": vals.get(key, np.nan),
            })
    return ratios, ratio_rows + overall_rows + suite_rows


def draw_panel(ax, title: str, ratios: dict[float, dict[str, float]], keeps: list[float], *, ymax: float | None = None):
    x = np.arange(len(keeps))
    width = 0.18
    offsets = {
        "ours": -1.5 * width,
        "action": -0.5 * width,
        "text": 0.5 * width,
        "random": 1.5 * width,
    }
    labels = {"ours": "Ours", "action": "Action Attn", "text": "Text Attn", "random": "Random"}
    for key in METHOD_KEYS:
        vals = [float(ratios.get(k, {}).get(key, np.nan)) for k in keeps]
        bars = ax.bar(x + offsets[key], vals, width=width, color=PALETTE[key], label=labels[key], edgecolor="none")
        for bar, val in zip(bars, vals):
            if not np.isfinite(val):
                continue
            text = f"{val:.1f}x" if val < 100 else f"{val:.0f}x"
            y = val * (1.06 if val < 20 else 1.035)
            ax.text(bar.get_x() + bar.get_width() / 2, y, text, ha="center", va="bottom", fontsize=8.5)
    ax.set_title(title, loc="left", fontsize=15, pad=5)
    ax.set_yscale("log")
    top = ymax if ymax is not None else max(20.0, np.nanmax([v for d in ratios.values() for v in d.values()]) * 1.6)
    ax.set_ylim(0.75, top)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(round(k * 100))}% keep" for k in keeps], fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(True, axis="y", which="both", alpha=0.22, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paper = Path(args.paper_ratio_csv)
    qwen_keeps = [0.5, 0.7, 0.8, 0.9]
    openvla_keeps = [0.3, 0.5, 0.7, 0.9]
    qwen = ratios_from_paper(paper, "Qwen3-VL-OFT corrected attention", qwen_keeps)
    openvla = ratios_from_paper(paper, "OpenVLA-OFT strong candidate", openvla_keeps)
    pi05, pi05_rows_out = pi05_rows(Path(args.mse_root), args.pi05_source)
    pi05_keeps = sorted(pi05)

    write_csv(
        out_dir / args.ratio_csv_name,
        [r for r in pi05_rows_out if "ratio_bad_over_good" in r],
        ["source", "keep", "prune", "good", "bad", "ratio_bad_over_good"],
    )
    write_csv(
        out_dir / args.overall_csv_name,
        [r for r in pi05_rows_out if "method_label" in r],
        ["source", "keep", "prune", "method", "method_label", "mse", "n"],
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), sharey=False)
    draw_panel(axes[0], "(a) Qwen3-VL", qwen, qwen_keeps, ymax=1200)
    draw_panel(axes[1], "(b) OpenVLA-OFT", openvla, openvla_keeps, ymax=90)
    draw_panel(axes[2], args.pi05_title, pi05, pi05_keeps, ymax=None)
    axes[0].set_ylabel("MSE ratio vs Ours (log)", fontsize=14)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=13, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.06, right=0.995, top=0.92, bottom=0.22, wspace=0.22)
    out = out_dir / f"{args.output_stem}.png"
    fig.savefig(out, dpi=280)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[PI05_MOTIVATION_FIG_DONE] {out}", flush=True)


if __name__ == "__main__":
    main()
