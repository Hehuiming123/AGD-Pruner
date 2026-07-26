#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/agd_pruner:$PWD:${PYTHONPATH:-}"

CACHE="${CACHE:-outputs/agd_pruner/openvla_oft_labels_10k/cache.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/agd_pruner/openvla_oft_ranker}"

python -m agd_core.train_ranker \
  --cache "${CACHE}" \
  --output "${OUTPUT_DIR}" \
  --hidden_dim 512 \
  --batch_size 64 \
  --epochs "${EPOCHS:-20}" \
  --lr "${LR:-5e-5}" \
  --pairs_per_frame "${PAIRS_PER_FRAME:-1024}" \
  --margin "${MARGIN:-0.1}"
