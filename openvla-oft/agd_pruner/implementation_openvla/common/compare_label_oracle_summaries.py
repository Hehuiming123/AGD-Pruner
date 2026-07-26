#!/usr/bin/env python3
"""Compare gradient-oracle MSE across different label versions."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", nargs="+", required=True, help="name=path entries")
    p.add_argument("--method", default="gradient")
    p.add_argument("--output_md", required=True)
    p.add_argument("--output_json", required=True)
    return p.parse_args()


def parse_entry(entry: str) -> tuple[str, Path]:
    if "=" not in entry:
        raise ValueError(f"Expected name=path, got {entry}")
    name, path = entry.split("=", 1)
    return name, Path(path)


def collect(root: Path, method: str):
    vals = defaultdict(list)
    files = sorted(root.glob("**/oracle_summary.json"))
    for path in files:
        try:
            obj = json.loads(path.read_text())
        except Exception:
            continue
        for key, row in obj.get("summary", {}).items():
            parts = key.split("/")
            if len(parts) < 3:
                continue
            suite, m, keep_s = parts[-3], parts[-2], parts[-1]
            if m != method or not keep_s.startswith("keep_"):
                continue
            try:
                keep = float(keep_s.replace("keep_", ""))
                mse = float(row["mse"])
            except Exception:
                continue
            vals[(suite, keep)].append(mse)
    return vals


def main():
    args = parse_args()
    raw = {}
    for entry in args.roots:
        name, root = parse_entry(entry)
        raw[name] = collect(root, args.method)

    keeps = sorted({keep for vals in raw.values() for (_, keep) in vals.keys()}, reverse=True)
    suites = sorted({suite for vals in raw.values() for (suite, _) in vals.keys()})

    overall_rows = []
    per_suite_rows = []
    for name, vals in raw.items():
        for keep in keeps:
            mses = [float(np.mean(vals[(suite, keep)])) for suite in suites if (suite, keep) in vals]
            if mses:
                overall_rows.append({"label": name, "keep": keep, "prune": 1.0 - keep, "mse": float(np.mean(mses)), "n_suites": len(mses)})
        for suite in suites:
            for keep in keeps:
                if (suite, keep) in vals:
                    per_suite_rows.append(
                        {
                            "label": name,
                            "suite": suite,
                            "keep": keep,
                            "prune": 1.0 - keep,
                            "mse": float(np.mean(vals[(suite, keep)])),
                        }
                    )

    # Relative to V1 if present.
    v1 = {(r["keep"]): r["mse"] for r in overall_rows if r["label"].lower().startswith("v1")}
    for r in overall_rows:
        base = v1.get(r["keep"])
        r["mse_vs_v1"] = r["mse"] / max(base, 1e-12) if base is not None else None

    out = {"overall": overall_rows, "per_suite": per_suite_rows}
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = []
    lines.append("# Label Gradient-Oracle MSE Comparison")
    lines.append("")
    lines.append(f"Method compared: `{args.method}`. Lower MSE is better.")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append("| Label | Prune | Keep | MSE | MSE/V1 | Suites |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in sorted(overall_rows, key=lambda x: (x["keep"], x["label"]), reverse=True):
        rel = "-" if r["mse_vs_v1"] is None else f"{r['mse_vs_v1']:.3f}"
        lines.append(f"| {r['label']} | {100*r['prune']:.0f}% | {100*r['keep']:.0f}% | {r['mse']:.8f} | {rel} | {r['n_suites']} |")
    lines.append("")
    lines.append("## Per Suite")
    lines.append("")
    lines.append("| Label | Suite | Prune | Keep | MSE |")
    lines.append("|---|---|---:|---:|---:|")
    for r in sorted(per_suite_rows, key=lambda x: (x["suite"], x["keep"], x["label"]), reverse=True):
        lines.append(f"| {r['label']} | {r['suite']} | {100*r['prune']:.0f}% | {100*r['keep']:.0f}% | {r['mse']:.8f} |")
    Path(args.output_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output_md)


if __name__ == "__main__":
    main()
