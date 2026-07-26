#!/usr/bin/env python3
"""Write a short decision report after complementary-selector oracle MSE."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--summary_csv", required=True)
    p.add_argument("--output_md", required=True)
    return p.parse_args()


def fnum(row, key, default=0.0):
    try:
        return float(row.get(key, default))
    except Exception:
        return float(default)


def main():
    args = parse_args()
    rows = list(csv.DictReader(open(args.summary_csv, "r", encoding="utf-8")))
    overall = [r for r in rows if r.get("suite") == "overall"]
    focus = [r for r in overall if round(100.0 * fnum(r, "prune_rate")) in {50, 70, 90}]
    focus.sort(key=lambda r: (fnum(r, "prune_rate"), fnum(r, "mse_vs_gate")))

    best_by_prune = {}
    for r in focus:
        prune = int(round(100.0 * fnum(r, "prune_rate")))
        if r.get("method") == "gate":
            continue
        if prune not in best_by_prune or fnum(r, "mse_vs_gate") < fnum(best_by_prune[prune], "mse_vs_gate"):
            best_by_prune[prune] = r

    lines = [
        "# Complementary Selector Follow-Up",
        "",
        "这个报告只用于决定下一步是否值得做在线 LIBERO。核心判断标准是固定预算下是否比 V1-new Gate 更接近 full action，同时 selector 额外开销不能太大。",
        "",
        "## High-Prune Offline Diagnostics",
        "",
        "| Prune | Method | MSE/Gate | MSE | Selection ms | CosSim | View0/View1 | Temporal IoU |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in focus:
        lines.append(
            f"| {100*fnum(r, 'prune_rate'):.0f}% | {r.get('method_name', r.get('method'))} | "
            f"{fnum(r, 'mse_vs_gate'):.4f} | {fnum(r, 'mse'):.6f} | "
            f"{fnum(r, 'selection_ms'):.3f} | {fnum(r, 'mean_selected_similarity'):.4f} | "
            f"{fnum(r, 'view0_tokens'):.1f}/{fnum(r, 'view1_tokens'):.1f} | "
            f"{fnum(r, 'temporal_iou'):.3f} |"
        )

    lines.extend(["", "## Suggested Next Step", ""])
    if not best_by_prune:
        lines.append("没有找到非 Gate 方法的有效汇总，先不要启动在线实验。")
    else:
        for prune, r in sorted(best_by_prune.items()):
            mse_vs_gate = fnum(r, "mse_vs_gate")
            sel_ms = fnum(r, "selection_ms")
            if mse_vs_gate < 0.995:
                verdict = "值得进入小规模在线验证"
            elif mse_vs_gate <= 1.005:
                verdict = "信号接近 Gate，建议先看可视化再决定"
            else:
                verdict = "暂不建议在线验证"
            lines.append(
                f"- prune{prune}: best={r.get('method_name', r.get('method'))}, "
                f"MSE/Gate={mse_vs_gate:.4f}, selection={sel_ms:.3f} ms, {verdict}。"
            )
    lines.extend(
        [
            "",
            "## Visualization",
            "",
            "后台会额外生成少量 MP4：V1-new Gate vs `gate_mmr_view` / `gate_mmr_view_mem`，重点看 keep=30% 和 keep=10%。这是离线 RLDS 帧可视化，不会占用 0-3 上的 MSE 任务，也不会启动真实在线推理。",
        ]
    )

    out = Path(args.output_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
