#!/usr/bin/env bash
set -euo pipefail

cd .

SUITE="${SUITE:-libero_spatial}"
METHOD="${METHOD:-fastv}"
PRUNE_RATE="${PRUNE_RATE:-0.7}"
FASTV_K="${FASTV_K:-3}"
FASTV_QUERY_MODE="${FASTV_QUERY_MODE:-last_token}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-18080}"
DTYPE="${DTYPE:-bf16}"

extra=()
if [[ -n "${PRETRAINED_CHECKPOINT:-}" ]]; then
  extra+=(--pretrained_checkpoint "${PRETRAINED_CHECKPOINT}")
fi
if [[ "${GLOBAL_TOPK:-0}" == "1" ]]; then
  extra+=(--global_topk)
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" python causal_pruning/common/server_fastv_pruning_policy.py \
  --suite "${SUITE}" \
  --method "${METHOD}" \
  --prune_rate "${PRUNE_RATE}" \
  --fastv_k "${FASTV_K}" \
  --fastv_query_mode "${FASTV_QUERY_MODE}" \
  --port "${PORT}" \
  --dtype "${DTYPE}" \
  "${extra[@]}"
