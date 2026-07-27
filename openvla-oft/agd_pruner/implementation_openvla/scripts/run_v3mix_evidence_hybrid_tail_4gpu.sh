#!/usr/bin/env bash
set -euo pipefail

# V3mix evidence-soft base + learned-risk hybrid tail repair.
#
# Motivation:
#   - V3mix + evidence_soft is the strongest observed prune70 configuration
#     (1903/2000 = 95.15%).
#   - Learned RiskHead / ACSD-style repair is the strongest observed prune90
#     direction (~89.5%).
#   - This script combines them conservatively: evidence_soft builds the base
#     fixed-budget set; RiskHead proposes a repair set; only a small low-sensitivity
#     tail of the base set may be swapped.
#
# The total keep count K is unchanged and token deletion still happens before
# the OpenVLA-OFT LLM forward.

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PIPELINE_DIR="${PIPELINE_DIR:-outputs/v3mix_evidence_hybrid_tail_pipeline_4gpu}"
EVAL_ROOT="${EVAL_ROOT:-outputs/v3mix_evidence_hybrid_tail_eval_4gpu}"
GPU_IDS="${GPU_IDS:-4 5 6 7}"
PORTS="${PORTS:-20840 20841 20842 20843}"
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5}"
NUM_TRIALS="${NUM_TRIALS:-50}"
RUN_PREFIX="${RUN_PREFIX:-v3mix_evidence_hybrid_tail}"
RUN_OFFLINE="${RUN_OFFLINE:-0}"
RUN_ONLINE="${RUN_ONLINE:-1}"
OFFLINE_NUM_STATES="${OFFLINE_NUM_STATES:-512}"
OFFLINE_LABEL_DIR="${OFFLINE_LABEL_DIR:-outputs/causal_pruning_v3_mixed_self_residual_labels}"

V3MIX_GATE="${V3MIX_GATE:-outputs/causal_pruning_v3mix_pure20_conservative_evidence/gate_sweep/v3mix_pure20_B_allrank_lr5e5_p1024/best.pt}"
RISK_HEAD_CHECKPOINT="${RISK_HEAD_CHECKPOINT:-outputs/joint_gate_risk_noview_20260612_075832/sweep/joint_noview_A_sw010_rw003_lr3e4_e16_p1024/best_risk.pt}"

mkdir -p "${PIPELINE_DIR}/logs" "${EVAL_ROOT}"
echo $$ > "${PIPELINE_DIR}/pipeline.pid"
exec > >(tee -a "${PIPELINE_DIR}/pipeline.log") 2>&1

echo "[V3MIX_HYBRID] $(date -Is) start"
echo "[V3MIX_HYBRID] PIPELINE_DIR=${PIPELINE_DIR}"
echo "[V3MIX_HYBRID] EVAL_ROOT=${EVAL_ROOT}"
echo "[V3MIX_HYBRID] GPU_IDS=${GPU_IDS}"
echo "[V3MIX_HYBRID] PORTS=${PORTS}"
echo "[V3MIX_HYBRID] PRUNE_RATES=${PRUNE_RATES}"
echo "[V3MIX_HYBRID] RUN_OFFLINE=${RUN_OFFLINE}"
echo "[V3MIX_HYBRID] RUN_ONLINE=${RUN_ONLINE}"
echo "[V3MIX_HYBRID] V3MIX_GATE=${V3MIX_GATE}"
echo "[V3MIX_HYBRID] RISK_HEAD_CHECKPOINT=${RISK_HEAD_CHECKPOINT}"

if [[ ! -f "${V3MIX_GATE}" ]]; then
  echo "[V3MIX_HYBRID][ERROR] missing V3MIX_GATE=${V3MIX_GATE}" >&2
  exit 2
fi
if [[ ! -f "${RISK_HEAD_CHECKPOINT}" ]]; then
  echo "[V3MIX_HYBRID][ERROR] missing RISK_HEAD_CHECKPOINT=${RISK_HEAD_CHECKPOINT}" >&2
  exit 2
fi

if [[ "${RUN_OFFLINE}" == "1" ]]; then
  echo "[V3MIX_HYBRID] running offline MSE sanity check"
  # keep ratios match prune50/70/90.  This is meant as a cheap gate before
  # burning full online rollouts.
  CUDA_VISIBLE_DEVICES="${OFFLINE_GPU_ID:-${GPU_IDS%% *}}" python causal_pruning/common/eval_oracle_mse.py \
    --label_dir "${OFFLINE_LABEL_DIR}" \
    --num_states "${OFFLINE_NUM_STATES}" \
    --keep_ratios 0.5 0.3 0.1 \
    --methods gate gate_guarded \
    --gate_checkpoint "${V3MIX_GATE}" \
    --risk_head_checkpoint "${RISK_HEAD_CHECKPOINT}" \
    --risk_mode evidence_soft \
    --risk_active_threshold 0.0 \
    --risk_scale_by_prune \
    --risk_prune_reference 0.70 \
    --risk_prune_power 2.0 \
    --risk_module_active_threshold 0.20 \
    --conditional_min_prune_for_safeguard 0.0 \
    --conditional_min_prune_for_semantic 0.0 \
    --min_view_budget_share 0.40 \
    --view_max_budget_share 0.60 \
    --conditional_spatial_threshold 0.25 \
    --semantic_anchor_ratio 0.04 \
    --semantic_iou_threshold 0.25 \
    --lambda_redundancy 0.035 \
    --candidate_ratio 1.5 \
    --hybrid_tail_repair \
    --hybrid_tail_seed_ratio_low 0.98 \
    --hybrid_tail_seed_ratio_high 0.82 \
    --hybrid_tail_max_replace_low 0.01 \
    --hybrid_tail_max_replace_high 0.10 \
    --output_dir "${PIPELINE_DIR}/offline_mse" \
    2>&1 | tee -a "${PIPELINE_DIR}/logs/offline_mse.log"
fi

if [[ "${RUN_ONLINE}" != "1" ]]; then
  echo "[V3MIX_HYBRID] RUN_ONLINE=${RUN_ONLINE}; skip online LIBERO evaluation"
  echo "[V3MIX_HYBRID] $(date -Is) DONE"
  exit 0
fi

if [[ -z "${PRUNE_RATES// }" ]]; then
  echo "[V3MIX_HYBRID][ERROR] RUN_ONLINE=1 but PRUNE_RATES is empty" >&2
  exit 3
fi

for prune in ${PRUNE_RATES}; do
  echo "[V3MIX_HYBRID] === prune=${prune} ==="
  EVAL_ROOT="${EVAL_ROOT}" \
  PIPELINE_DIR="${PIPELINE_DIR}" \
  GPU_IDS="${GPU_IDS}" \
  PORTS="${PORTS}" \
  VERSION="v1" \
  METHOD="gate" \
  SELECTION_POLICY="guarded" \
  GUARDED_BASE_BUDGET_POLICY="per_camera" \
  RUN_PREFIX="${RUN_PREFIX}" \
  PRUNE_RATES="${prune}" \
  NUM_TRIALS="${NUM_TRIALS}" \
  GATE_CHECKPOINT="${V3MIX_GATE}" \
  RISK_HEAD_CHECKPOINT="${RISK_HEAD_CHECKPOINT}" \
  RISK_MODE="evidence_soft" \
  RISK_ACTIVE_THRESHOLD="0.0" \
  RISK_SCALE_BY_PRUNE="1" \
  RISK_PRUNE_REFERENCE="0.70" \
  RISK_PRUNE_POWER="2.0" \
  RISK_MODULE_ACTIVE_THRESHOLD="0.20" \
  ENABLE_VIEW_COMPLEMENT="1" \
  ENABLE_REDUNDANCY="1" \
  ENABLE_SEMANTIC_ANCHOR="1" \
  VIEW_MIN_BUDGET_SHARE="0.40" \
  VIEW_MAX_BUDGET_SHARE="0.60" \
  REDUNDANCY_MODE="spatial_nms" \
  LAMBDA_REDUNDANCY="0.035" \
  CANDIDATE_RATIO="1.5" \
  CONDITIONAL_SPATIAL_THRESHOLD="0.25" \
  SEMANTIC_ANCHOR_RATIO="0.04" \
  SEMANTIC_IOU_THRESHOLD="0.25" \
  CONDITIONAL_MIN_PRUNE_FOR_SAFEGUARD="0.0" \
  CONDITIONAL_MIN_PRUNE_FOR_SEMANTIC="0.0" \
  GUARDED_TAIL_REPAIR="0" \
  HYBRID_TAIL_REPAIR="1" \
  HYBRID_TAIL_SEED_RATIO_LOW="0.98" \
  HYBRID_TAIL_SEED_RATIO_HIGH="0.82" \
  HYBRID_TAIL_MAX_REPLACE_LOW="0.01" \
  HYBRID_TAIL_MAX_REPLACE_HIGH="0.10" \
  bash causal_pruning/scripts/run_action_causal_set_online_eval_4gpu.sh
done

echo "[V3MIX_HYBRID] $(date -Is) ALL DONE"
