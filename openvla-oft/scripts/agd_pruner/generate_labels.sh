#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/agd_pruner:$PWD:${PYTHONPATH:-}"

CHECKPOINT="${CHECKPOINT:-checkpoints/openvla_oft/libero_all}"
DATA_ROOT="${DATA_ROOT:-data/modified_libero_rlds}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/agd_pruner/openvla_oft_labels_10k}"
NUM_FRAMES="${NUM_FRAMES:-10000}"
ALPHA="${ALPHA:-1.0}"

python -m agd_core.offline_labels \
  --adapter agd_openvla_oft.adapter:OpenVLAOFTAdapter \
  --checkpoint "${CHECKPOINT}" \
  --data "${DATA_ROOT}" \
  --output "${OUTPUT_DIR}" \
  --num_frames "${NUM_FRAMES}" \
  --alpha "${ALPHA}"

python -m agd_core.materialize_cache \
  --labels "${OUTPUT_DIR}/labels.pt" \
  --output "${OUTPUT_DIR}/cache.pt"
