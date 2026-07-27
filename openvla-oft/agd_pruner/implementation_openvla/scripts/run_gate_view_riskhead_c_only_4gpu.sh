#!/usr/bin/env bash
set -euo pipefail

# Run only the learned-RiskHead C variant on four GPUs.
#
# C = gate_view dynamic cross-view budget + learned RiskHead intra-view repair.
# The view budget is always assigned by sensitivity mass first.  RiskHead only
# controls intra-view safeguards such as redundancy suppression and semantic
# rescue, so it does not fight with gate_view's cross-view allocation.

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PIPELINE_DIR="${PIPELINE_DIR:-outputs/gate_view_riskhead_c_only_4gpu}"
EVAL_ROOT="${EVAL_ROOT:-outputs/gate_view_riskhead_c_only_eval}"
GPU_IDS="${GPU_IDS:-0 1 2 3}"
PORTS="${PORTS:-20940 20941 20942 20943}"
RUN_PREFIX="${RUN_PREFIX:-gate_view_C_risk_intraview}"
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5}"

GATE_CHECKPOINT="${GATE_CHECKPOINT:?missing GATE_CHECKPOINT}"
RISK_HEAD_CHECKPOINT="${RISK_HEAD_CHECKPOINT:?missing RISK_HEAD_CHECKPOINT}"

mkdir -p "${PIPELINE_DIR}/logs" "${EVAL_ROOT}"
echo $$ > "${PIPELINE_DIR}/pipeline.pid"
exec > >(tee -a "${PIPELINE_DIR}/pipeline.log") 2>&1

echo "[C_ONLY_4GPU] $(date -Is) start"
echo "[C_ONLY_4GPU] PIPELINE_DIR=${PIPELINE_DIR}"
echo "[C_ONLY_4GPU] EVAL_ROOT=${EVAL_ROOT}"
echo "[C_ONLY_4GPU] GPU_IDS=${GPU_IDS}"
echo "[C_ONLY_4GPU] PORTS=${PORTS}"
echo "[C_ONLY_4GPU] RUN_PREFIX=${RUN_PREFIX}"
echo "[C_ONLY_4GPU] PRUNE_RATES=${PRUNE_RATES}"
echo "[C_ONLY_4GPU] GATE_CHECKPOINT=${GATE_CHECKPOINT}"
echo "[C_ONLY_4GPU] RISK_HEAD_CHECKPOINT=${RISK_HEAD_CHECKPOINT}"

if [[ ! -f "${GATE_CHECKPOINT}" ]]; then
  echo "[C_ONLY_4GPU][ERROR] missing GATE_CHECKPOINT=${GATE_CHECKPOINT}" >&2
  exit 2
fi
if [[ ! -f "${RISK_HEAD_CHECKPOINT}" ]]; then
  echo "[C_ONLY_4GPU][ERROR] missing RISK_HEAD_CHECKPOINT=${RISK_HEAD_CHECKPOINT}" >&2
  exit 2
fi

for prune in ${PRUNE_RATES}; do
  echo "[C_ONLY_4GPU] === C learned RiskHead prune=${prune} ==="
  EVAL_ROOT="${EVAL_ROOT}" \
  PIPELINE_DIR="${PIPELINE_DIR}" \
  GPU_IDS="${GPU_IDS}" \
  PORTS="${PORTS}" \
  METHOD="gate" \
  SELECTION_POLICY="guarded" \
  GUARDED_BASE_BUDGET_POLICY="view_adaptive" \
  RUN_PREFIX="${RUN_PREFIX}" \
  PRUNE_RATES="${prune}" \
  GATE_CHECKPOINT="${GATE_CHECKPOINT}" \
  RISK_MODE="learned" \
  RISK_HEAD_CHECKPOINT="${RISK_HEAD_CHECKPOINT}" \
  RISK_ACTIVE_THRESHOLD="0.0" \
  VIEW_MIN_BUDGET_SHARE="0.35" \
  VIEW_MAX_BUDGET_SHARE="0.65" \
  ENABLE_REDUNDANCY="1" \
  ENABLE_VIEW_COMPLEMENT="0" \
  ENABLE_SEMANTIC_ANCHOR="1" \
  REDUNDANCY_MODE="spatial_nms" \
  LAMBDA_REDUNDANCY="0.035" \
  CANDIDATE_RATIO="1.5" \
  SEMANTIC_ANCHOR_RATIO="0.04" \
  SEMANTIC_IOU_THRESHOLD="0.25" \
  RISK_SCALE_BY_PRUNE="1" \
  RISK_PRUNE_REFERENCE="0.70" \
  RISK_PRUNE_POWER="2.0" \
  RISK_MODULE_ACTIVE_THRESHOLD="0.20" \
  GUARDED_TAIL_REPAIR="1" \
  TAIL_SEED_RATIO_LOW="0.95" \
  TAIL_SEED_RATIO_HIGH="0.70" \
  TAIL_MAX_REPLACE_LOW="0.02" \
  TAIL_MAX_REPLACE_HIGH="0.15" \
  bash causal_pruning/scripts/run_action_causal_set_online_eval_4gpu.sh
done

echo "[C_ONLY_4GPU] $(date -Is) ALL DONE"
