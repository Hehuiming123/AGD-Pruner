#!/usr/bin/env python3
"""Inspect the loaded PI0.5 Linen/NNX bridge without changing model weights."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "openpi" / "src"):
    sys.path.insert(0, str(path))

from openpi.policies import policy_config
from openpi.training import config


def main() -> None:
    policy = policy_config.create_trained_policy(
        config.get_config("pi05_libero"), "gs://openpi-assets/checkpoints/pi05_libero"
    )
    llm = policy._model.PaliGemma.llm
    print("type", type(llm))
    print("linen_attributes", getattr(llm, "linen_attributes", None))
    for name in ("module", "params", "batch_stats", "variables", "rngs"):
        try:
            value = getattr(llm, name)
            print(name, type(value), repr(value)[:500])
        except Exception as exc:  # diagnostic only
            print(name, "ERROR", repr(exc))
    print("public", [name for name in dir(llm) if not name.startswith("_")])


if __name__ == "__main__":
    main()
