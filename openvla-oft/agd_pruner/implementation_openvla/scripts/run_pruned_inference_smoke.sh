#!/usr/bin/env bash
set -euo pipefail

cd .

VERSION="${VERSION:-v1}"
GPU_ID="${GPU_ID:-0}"
SUITE="${SUITE:-libero_spatial}"
METHOD="${METHOD:-gradient}"
KEEP_RATIO="${KEEP_RATIO:-0.3}"
STATE_INDEX="${STATE_INDEX:-0}"

if [[ "${VERSION}" == "v2" ]]; then
  SUBDIR="v2_expert_residual"
  LABEL_DIR="${LABEL_DIR:-outputs/causal_pruning_v2_expert_residual_labels_512}"
else
  SUBDIR="v1_self_action"
  LABEL_DIR="${LABEL_DIR:-outputs/causal_pruning_v1_self_action_labels_512}"
fi

extra=()
if [[ "${METHOD}" == "gate" ]]; then
  if [[ -z "${GATE_CHECKPOINT:-}" ]]; then
    echo "GATE_CHECKPOINT is required for METHOD=gate" >&2
    exit 2
  fi
  extra+=(--gate_checkpoint "${GATE_CHECKPOINT}")
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" python "causal_pruning/${SUBDIR}/smoke_pruned_inference.py" \
  --label_dir "${LABEL_DIR}" \
  --suite "${SUITE}" \
  --state_index "${STATE_INDEX}" \
  --method "${METHOD}" \
  --keep_ratio "${KEEP_RATIO}" \
  "${extra[@]}"
