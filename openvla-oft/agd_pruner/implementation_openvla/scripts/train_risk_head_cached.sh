#!/usr/bin/env bash
set -euo pipefail

cd .
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

GPU_ID="${GPU_ID:-0}"
CACHE_DIR="${CACHE_DIR:-outputs/causal_pruning_v1_action_causal_set_cache_cr2_lam005}"
GATE_CHECKPOINT="${GATE_CHECKPOINT:?GATE_CHECKPOINT is required}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/risk_head_cached}"
KEEP_RATIOS="${KEEP_RATIOS:-0.7 0.5 0.3 0.1}"
EPOCHS="${EPOCHS:-12}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-3e-4}"
HIDDEN_DIM="${HIDDEN_DIM:-32}"
MAX_SAMPLES="${MAX_SAMPLES:-}"

args=(
  --cache_dir "${CACHE_DIR}"
  --gate_checkpoint "${GATE_CHECKPOINT}"
  --output_dir "${OUTPUT_DIR}"
  --keep_ratios ${KEEP_RATIOS}
  --epochs "${EPOCHS}"
  --batch_size "${BATCH_SIZE}"
  --lr "${LR}"
  --hidden_dim "${HIDDEN_DIM}"
)
if [[ -n "${MAX_SAMPLES}" ]]; then
  args+=(--max_samples "${MAX_SAMPLES}")
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" python causal_pruning/common/train_risk_head_cached.py "${args[@]}"
