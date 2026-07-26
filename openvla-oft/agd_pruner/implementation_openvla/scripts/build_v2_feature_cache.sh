#!/usr/bin/env bash
set -euo pipefail

cd .

GPU_ID="${GPU_ID:-0}"
LABEL_DIR="${LABEL_DIR:-outputs/causal_pruning_v2_expert_residual_labels_full}"
CACHE_DIR="${CACHE_DIR:-outputs/causal_pruning_v2_feature_cache}"
BATCH_SIZE="${BATCH_SIZE:-128}"
SHARD_SIZE="${SHARD_SIZE:-1024}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" python causal_pruning/v2_expert_residual/extract_feature_cache.py \
  --label_dir "${LABEL_DIR}" \
  --output_dir "${CACHE_DIR}" \
  --batch_size "${BATCH_SIZE}" \
  --shard_size "${SHARD_SIZE}" \
  --overwrite
