#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/agd_pruner:$PWD:$PWD/sim_cogact:${PYTHONPATH:-}"

CHECKPOINT="${CHECKPOINT:-checkpoints/CogACT-Base}"
DATA_ROOT="${DATA_ROOT:-data/fractal20220817_data}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/agd_pruner/cogact_labels_10k}"
NUM_FRAMES="${NUM_FRAMES:-10000}"
ALPHA="${ALPHA:-1.0}"

python -m agd_core.offline_labels \
  --adapter agd_cogact.adapter:CogACTAdapter \
  --checkpoint "${CHECKPOINT}" \
  --data "${DATA_ROOT}" \
  --output "${OUTPUT_DIR}" \
  --num_frames "${NUM_FRAMES}" \
  --alpha "${ALPHA}"

python -m agd_core.materialize_cache \
  --labels "${OUTPUT_DIR}/labels.pt" \
  --output "${OUTPUT_DIR}/cache.pt"
