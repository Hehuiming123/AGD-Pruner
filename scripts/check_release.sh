#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python - <<'PY'
import agd_core
print("AGD core import OK:", agd_core.__name__)
PY
