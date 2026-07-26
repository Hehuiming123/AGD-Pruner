#!/usr/bin/env python3
"""Clean 512-token PI0.5 final-action label generation entrypoint.

This wrapper intentionally leaves the original 768-token-compatible generator
untouched.  It forces the newer fast-valid-view path so LIBERO's masked third
image slot is physically skipped during offline label/cache extraction:

  two active views x 256 projected visual tokens = 512 visual tokens.

The underlying generator already fail-closes if ``--fast_valid_views`` does not
produce exactly 512 valid tokens, so this file is the safer entrypoint for
future clean label runs and Gate retraining.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code_for_analysis.pi05_pruning import generate_rlds_uniform20_final_action_kv_labels_cache as base


def main() -> None:
    args = base.parse_args()
    # Clean PI0.5 LIBERO labels should never include the padded third view.
    # Keep the command-line flag accepted for compatibility, but force it on.
    args.fast_valid_views = True

    if args.mode == "suite":
        base.run_suite(args)
    elif args.mode == "finalize":
        base.finalize(args)
    elif args.mode == "summary":
        base.summary(args)
    else:  # argparse should make this unreachable.
        raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
