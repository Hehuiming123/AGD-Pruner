#!/usr/bin/env bash
set -euo pipefail

cd .

VERSION="${VERSION:-v1}"
GPU_ID="${GPU_ID:-0}"
NUM_STATES="${NUM_STATES:-512}"
KEEP_RATIOS="${KEEP_RATIOS:-0.9 0.7 0.5 0.3}"

if [[ "${VERSION}" == "v2" ]]; then
  SUBDIR="v2_expert_residual"
  LABEL_DIR="${LABEL_DIR:-outputs/causal_pruning_v2_expert_residual_labels_full}"
  OUT_DIR="${OUT_DIR:-outputs/causal_pruning_v2_gate_offline_mse}"
else
  SUBDIR="v1_self_action"
  LABEL_DIR="${LABEL_DIR:-outputs/causal_pruning_v1_self_action_labels_full}"
  OUT_DIR="${OUT_DIR:-outputs/causal_pruning_v1_gate_offline_mse}"
fi

if [[ -z "${GATE_CHECKPOINT:-}" ]]; then
  echo "GATE_CHECKPOINT is required" >&2
  exit 2
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" python "causal_pruning/${SUBDIR}/eval_oracle_mse.py" \
  --label_dir "${LABEL_DIR}" \
  --num_states "${NUM_STATES}" \
  --keep_ratios ${KEEP_RATIOS} \
  --methods gate gradient action_attention text_attention vl_semantic_attention random \
  --gate_checkpoint "${GATE_CHECKPOINT}" \
  --output_dir "${OUT_DIR}"

python "causal_pruning/${SUBDIR}/summarize_oracle_mse.py" \
  --summary_json "${OUT_DIR}/oracle_summary.json" \
  --output_md "${OUT_DIR}/oracle_summary.md"
