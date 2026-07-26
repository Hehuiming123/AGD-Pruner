#!/usr/bin/env python3
"""Insert completed FastV online results into the pruning comparison docs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


SUITES = [
    ("libero_spatial", "Spatial"),
    ("libero_object", "Object"),
    ("libero_goal", "Goal"),
    ("libero_10", "LIBERO-10"),
]
PRUNES = [0.30, 0.50, 0.70, 0.90]
FULL_BASELINE_RATE = 0.9510


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--eval_root", required=True)
    p.add_argument("--run_prefix", default="openvla_oft_fastv_layer_pruning")
    p.add_argument("--csv_path", default="../docs/OpenVLA_OFT_Pruning_Best_and_Baseline_Comparison_2026_06_16.csv")
    p.add_argument("--md_path", default="../docs/OpenVLA_OFT_Pruning_Best_and_Baseline_Comparison_2026_06_16.md")
    p.add_argument("--require_complete", action="store_true")
    return p.parse_args()


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def summary_path(eval_root: Path, prefix: str, suite: str, prune: float) -> Path:
    tag = f"{int(round(prune * 100)):02d}"
    return eval_root / f"{prefix}_fastv_{suite}_prune{tag}_50x10tasks" / "summary.json"


def fmt_cell(successes: int, episodes: int) -> str:
    rate = 0.0 if episodes == 0 else 100.0 * successes / episodes
    return f"{successes}/{episodes} {rate:.2f}%"


def build_rows(eval_root: Path, prefix: str, require_complete: bool) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    missing: list[str] = []
    for prune in PRUNES:
        suite_cells = {}
        total_success = 0
        total_episodes = 0
        for suite, label in SUITES:
            path = summary_path(eval_root, prefix, suite, prune)
            if not path.exists():
                missing.append(str(path))
                continue
            obj = load_summary(path)
            episodes = int(obj.get("total_episodes", 0))
            successes = int(obj.get("total_successes", 0))
            suite_cells[label] = fmt_cell(successes, episodes)
            total_success += successes
            total_episodes += episodes
        if missing and require_complete:
            continue
        if len(suite_cells) != len(SUITES):
            continue
        overall_rate = 0.0 if total_episodes == 0 else total_success / total_episodes
        rows.append(
            {
                "Prune": f"{int(round(prune * 100))}%",
                "Method": "FastV",
                "Pruning position": "layer pruning",
                "Status": "complete",
                "Spatial": suite_cells["Spatial"],
                "Object": suite_cells["Object"],
                "Goal": suite_cells["Goal"],
                "LIBERO-10": suite_cells["LIBERO-10"],
                "Overall": fmt_cell(total_success, total_episodes),
                "Relative Full": f"{100.0 * overall_rate / FULL_BASELINE_RATE:.2f}%",
            }
        )
    if missing and require_complete:
        raise SystemExit("Missing FastV summaries:\n" + "\n".join(missing))
    return rows


def update_csv(path: Path, fastv_rows: list[dict[str, str]]) -> None:
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = [r for r in reader if r.get("Method") != "FastV"]
    out: list[dict[str, str]] = []
    inserted = False
    for row in rows:
        if not inserted and row.get("Method") == "VLA-Cache":
            out.extend(fastv_rows)
            inserted = True
        out.append(row)
    if not inserted:
        out.extend(fastv_rows)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out)


def md_row(row: dict[str, str]) -> str:
    fields = ["Prune", "Method", "Pruning position", "Status", "Spatial", "Object", "Goal", "LIBERO-10", "Overall", "Relative Full"]
    return "| " + " | ".join(row[k] for k in fields) + " |"


def update_md(path: Path, fastv_rows: list[dict[str, str]]) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    table_start = next(i for i, line in enumerate(lines) if line.startswith("| Prune | Method |"))
    table_end = table_start + 1
    while table_end < len(lines) and lines[table_end].startswith("|"):
        table_end += 1
    table = [line for line in lines[table_start:table_end] if "| FastV |" not in line]
    insert_at = len(table)
    for i, line in enumerate(table):
        if "| VLA-Cache |" in line:
            insert_at = i
            break
    fastv_md = [md_row(r) for r in fastv_rows]
    table = table[:insert_at] + fastv_md + table[insert_at:]
    new_lines = lines[:table_start] + table + lines[table_end:]
    note = "- `FastV` is rerun with online OpenVLA-OFT inference. It uses FastV `fastv_k=3` / `last_token` attention scores, then applies the selected mask through the same pre-LLM real token-deletion harness used for the reproduced VLA-Pruner rows; the table records it as `layer pruning` to match the method family convention."
    if not any("`FastV` is rerun" in line for line in new_lines):
        notes_idx = next((i for i, line in enumerate(new_lines) if line.strip() == "Notes:"), None)
        if notes_idx is None:
            new_lines.extend(["", "Notes:", "", note])
        else:
            insert_note_at = notes_idx + 2 if notes_idx + 1 < len(new_lines) and new_lines[notes_idx + 1] == "" else notes_idx + 1
            new_lines.insert(insert_note_at, note)
    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    fastv_rows = build_rows(Path(args.eval_root), args.run_prefix, args.require_complete)
    if len(fastv_rows) != len(PRUNES):
        raise SystemExit(f"Expected {len(PRUNES)} FastV rows, got {len(fastv_rows)}")
    update_csv(Path(args.csv_path), fastv_rows)
    update_md(Path(args.md_path), fastv_rows)
    for row in fastv_rows:
        print(row)


if __name__ == "__main__":
    main()
