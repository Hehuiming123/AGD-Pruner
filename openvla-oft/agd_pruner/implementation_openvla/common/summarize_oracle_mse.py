#!/usr/bin/env python3
"""Render oracle/Gate MSE summaries into a compact markdown table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--summary_json", required=True)
    p.add_argument("--output_md", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    path = Path(args.summary_json)
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for key, val in obj.get("summary", {}).items():
        parts = key.split("/")
        suite, method, keep = parts[0], parts[1], parts[2].replace("keep_", "")
        rows.append(
            {
                "suite": suite,
                "method": method,
                "keep": keep,
                "n": val.get("n"),
                "mse": val.get("mse"),
                "kept_tokens": val.get("kept_tokens"),
                "pruned_forward_s": val.get("pruned_forward_s"),
            }
        )
    rows.sort(key=lambda r: (r["suite"], float(r["keep"]), r["method"]))
    lines = [
        "# Oracle / Gate MSE Summary",
        "",
        f"Source: `{path}`",
        "",
        "| suite | keep | method | n | MSE | kept tokens | pruned forward s |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['suite']} | {float(r['keep']):.2f} | {r['method']} | {r['n']} | "
            f"{float(r['mse']):.8f} | {float(r['kept_tokens']):.1f} | {float(r['pruned_forward_s']):.4f} |"
        )
    out = Path(args.output_md) if args.output_md else path.with_suffix(".md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
