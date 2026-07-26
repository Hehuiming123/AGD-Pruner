#!/usr/bin/env python3
"""Unified LIBERO / LIBERO-Plus benchmark utilities.

This adapter keeps the pruning evaluation loop independent from the concrete
LIBERO package mounted in the Python environment.  Standard LIBERO and
LIBERO-Plus both expose a ``libero.libero.benchmark`` registry and compatible
task/env APIs, but they differ in task scale and optional category metadata.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


DEFAULT_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


@dataclass(frozen=True)
class BenchmarkSpec:
    """Description of a resolved LIBERO-like benchmark suite."""

    family: str
    suite_name: str
    n_tasks: int
    max_steps: int
    has_category_metadata: bool
    libero_home: str | None
    bddl_root: str


def _resolve_family(family: str) -> str:
    if family != "auto":
        if family not in {"libero", "libero_plus"}:
            raise ValueError(f"Unknown benchmark_family={family!r}; expected auto/libero/libero_plus")
        return family

    # LIBERO-Plus is usually selected by launching the client with LIBERO_HOME
    # and PYTHONPATH pointing to the LIBERO-Plus checkout.  Its benchmark tree
    # contains task_classification.json, which the original LIBERO eval does not
    # normally require.
    home = os.environ.get("LIBERO_HOME")
    if home and (Path(home) / "libero/libero/benchmark/task_classification.json").exists():
        return "libero_plus"
    return "libero"


def get_benchmark_dict() -> dict[str, Any]:
    return benchmark.get_benchmark_dict()


def get_task_suite(suite_name: str):
    suites = get_benchmark_dict()
    if suite_name not in suites:
        available = ", ".join(sorted(suites.keys()))
        raise KeyError(f"Unknown task suite {suite_name!r}. Available suites: {available}")
    return suites[suite_name]()


def get_max_steps(suite_name: str, max_steps_override: int | None = None) -> int:
    if max_steps_override is not None and max_steps_override > 0:
        return int(max_steps_override)
    if suite_name not in DEFAULT_MAX_STEPS:
        raise KeyError(
            f"No default max_steps for suite {suite_name!r}. "
            "Pass --max_steps explicitly for new LIBERO/LIBERO-Plus suites."
        )
    return DEFAULT_MAX_STEPS[suite_name]


def get_category_mapping(suite_name: str) -> dict[int, tuple[str, str]]:
    """Return task_id -> (category, name) when LIBERO-Plus metadata exists."""

    candidates = []
    if os.environ.get("LIBERO_HOME"):
        candidates.append(Path(os.environ["LIBERO_HOME"]) / "libero/libero/benchmark/task_classification.json")
    try:
        candidates.append(Path(get_libero_path("benchmark")) / "task_classification.json")
    except Exception:
        pass

    for path in candidates:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if suite_name not in data:
            continue
        mapping: dict[int, tuple[str, str]] = {}
        for item in data[suite_name]:
            # LIBERO-Plus metadata is 1-indexed in its official eval scripts.
            raw_id = int(item["id"])
            mapping[raw_id - 1] = (str(item.get("category", "unknown")), str(item.get("name", raw_id)))
        return mapping
    return {}


def get_libero_like_env(task, resolution: int = 256, seed: int = 0):
    """Create an OffScreenRenderEnv for either LIBERO or LIBERO-Plus task objects."""

    task_description = task.language
    task_bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=str(task_bddl_file),
        camera_heights=resolution,
        camera_widths=resolution,
    )
    env.seed(seed)
    return env, task_description


def resolve_benchmark_spec(
    suite_name: str,
    benchmark_family: str = "auto",
    max_steps_override: int | None = None,
) -> BenchmarkSpec:
    family = _resolve_family(benchmark_family)
    task_suite = get_task_suite(suite_name)
    category_mapping = get_category_mapping(suite_name)
    return BenchmarkSpec(
        family=family,
        suite_name=suite_name,
        n_tasks=int(task_suite.n_tasks),
        max_steps=get_max_steps(suite_name, max_steps_override),
        has_category_metadata=bool(category_mapping),
        libero_home=os.environ.get("LIBERO_HOME"),
        bddl_root=str(get_libero_path("bddl_files")),
    )


def _main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark_family", default="auto", choices=["auto", "libero", "libero_plus"])
    p.add_argument("--suite", default=None)
    p.add_argument("--max_steps", type=int, default=None)
    args = p.parse_args()

    suites = sorted(get_benchmark_dict().keys())
    print(json.dumps({"available_suites": suites, "LIBERO_HOME": os.environ.get("LIBERO_HOME")}, indent=2))
    if args.suite:
        spec = resolve_benchmark_spec(args.suite, args.benchmark_family, args.max_steps)
        mapping = get_category_mapping(args.suite)
        print(json.dumps({**spec.__dict__, "num_category_entries": len(mapping)}, indent=2))


if __name__ == "__main__":
    _main()
