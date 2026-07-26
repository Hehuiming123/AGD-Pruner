#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/agd_pruner:$PWD/src:$PWD:${PYTHONPATH:-}"

CHECKPOINT="${CHECKPOINT:-checkpoints/pi05_libero}"
DATA_ROOT="${DATA_ROOT:-data/modified_libero_lerobot}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/agd_pruner/pi05_labels_10k}"
NUM_FRAMES="${NUM_FRAMES:-10000}"
ALPHA="${ALPHA:-1.0}"

python -m agd_core.offline_labels \
  --adapter agd_pi05.adapter:PI05Adapter \
  --checkpoint "${CHECKPOINT}" \
  --data "${DATA_ROOT}" \
  --output "${OUTPUT_DIR}" \
  --num_frames "${NUM_FRAMES}" \
  --alpha "${ALPHA}"

python -m agd_core.materialize_cache \
  --labels "${OUTPUT_DIR}/labels.pt" \
  --output "${OUTPUT_DIR}/cache.pt"
