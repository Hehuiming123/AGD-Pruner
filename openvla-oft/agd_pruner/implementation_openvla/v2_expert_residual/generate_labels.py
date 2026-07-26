#!/usr/bin/env python3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.generate_labels import main

if __name__ == "__main__":
    sys.argv.insert(1, "--version")
    sys.argv.insert(2, "v2_expert_residual")
    main()
