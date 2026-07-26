#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-agd-pruner}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
WITH_BACKBONE="${WITH_BACKBONE:-none}"

cd "$(dirname "$0")/.."

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}" pip
  fi
  conda activate "${ENV_NAME}"
else
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements/base.txt

case "${WITH_BACKBONE}" in
  none)
    ;;
  openvla_oft)
    python -m pip install -r requirements/openvla_oft.txt
    ;;
  pi05)
    python -m pip install -r requirements/pi05.txt
    ;;
  cogact)
    python -m pip install -r requirements/cogact.txt
    ;;
  all)
    python -m pip install -r requirements/openvla_oft.txt
    python -m pip install -r requirements/pi05.txt
    python -m pip install -r requirements/cogact.txt
    ;;
  *)
    echo "Unknown WITH_BACKBONE=${WITH_BACKBONE}" >&2
    echo "Use one of: none, openvla_oft, pi05, cogact, all." >&2
    exit 2
    ;;
esac

python -m pip install -e .
python - <<'PY'
import agd_core
print("AGD-Pruner environment is ready.")
print("Loaded package:", agd_core.__name__)
PY
