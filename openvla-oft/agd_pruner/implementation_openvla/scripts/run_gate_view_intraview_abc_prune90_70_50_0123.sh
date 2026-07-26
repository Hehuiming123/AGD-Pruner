#!/usr/bin/env bash
set -euo pipefail

# Clean gate-view + intra-view safeguard ABC comparison on GPUs 0-3.
#
# A: pure gate_view
# B: gate_view + evidence_soft intra-view safeguards
# C: gate_view + learned RiskHead intra-view safeguards
#
# Cross-view budget is handled only by gate_view causal-mass allocation.
# Evidence / RiskHead modules only repair tokens inside those view budgets.

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PIPELINE_DIR="${PIPELINE_DIR:-outputs/gate_view_intraview_abc_prune90_70_50_0123}"
EVAL_ROOT="${EVAL_ROOT:-outputs/gate_view_intraview_abc_prune90_70_50_eval_0123}"
mkdir -p "${PIPELINE_DIR}/logs" "${EVAL_ROOT}"
echo $$ > "${PIPELINE_DIR}/pipeline.pid"
exec > >(tee -a "${PIPELINE_DIR}/pipeline.log") 2>&1

V3MIX_GATE="${V3MIX_GATE:-outputs/causal_pruning_v3mix_pure20_conservative_evidence/gate_sweep/v3mix_pure20_B_allrank_lr5e5_p1024/best.pt}"
RISK_HEAD="${RISK_HEAD:-outputs/causal_pruning_v3_mixed_joint_gate_risk/joint_gate_risk_sweep/joint_D_sw020_rw005_lr1e4_h512_e20/best_risk.pt}"
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5}"

echo "[GATE_VIEW_INTRAVIEW_ABC_0123] $(date -Is) start"
echo "[GATE_VIEW_INTRAVIEW_ABC_0123] EVAL_ROOT=${EVAL_ROOT}"
echo "[GATE_VIEW_INTRAVIEW_ABC_0123] PIPELINE_DIR=${PIPELINE_DIR}"
echo "[GATE_VIEW_INTRAVIEW_ABC_0123] PRUNE_RATES=${PRUNE_RATES}"
echo "[GATE_VIEW_INTRAVIEW_ABC_0123] V3MIX_GATE=${V3MIX_GATE}"
echo "[GATE_VIEW_INTRAVIEW_ABC_0123] RISK_HEAD=${RISK_HEAD}"

if [[ ! -f "${V3MIX_GATE}" ]]; then
  echo "[GATE_VIEW_INTRAVIEW_ABC_0123][ERROR] missing V3MIX_GATE=${V3MIX_GATE}" >&2
  exit 2
fi
if [[ ! -f "${RISK_HEAD}" ]]; then
  echo "[GATE_VIEW_INTRAVIEW_ABC_0123][ERROR] missing RISK_HEAD=${RISK_HEAD}" >&2
  exit 2
fi

common_env() {
  export EVAL_ROOT="${EVAL_ROOT}"
  export PIPELINE_DIR="${PIPELINE_DIR}"
  export GPU_IDS="0 1 2 3"
  export PORTS="20940 20941 20942 20943"
  export METHOD="gate"
  export VIEW_MIN_BUDGET_SHARE="0.35"
  export VIEW_MAX_BUDGET_SHARE="0.65"
  export REDUNDANCY_MODE="spatial_nms"
  export LAMBDA_REDUNDANCY="0.035"
  export CANDIDATE_RATIO="1.5"
  export CONDITIONAL_SPATIAL_THRESHOLD="0.25"
  export SEMANTIC_ANCHOR_RATIO="0.04"
  export SEMANTIC_IOU_THRESHOLD="0.25"
  export RISK_SCALE_BY_PRUNE="1"
  export RISK_PRUNE_REFERENCE="0.70"
  export RISK_PRUNE_POWER="2.0"
  export RISK_MODULE_ACTIVE_THRESHOLD="0.20"
  export GUARDED_TAIL_REPAIR="1"
  export TAIL_SEED_RATIO_LOW="0.95"
  export TAIL_SEED_RATIO_HIGH="0.70"
  export TAIL_MAX_REPLACE_LOW="0.02"
  export TAIL_MAX_REPLACE_HIGH="0.15"
}

run_a() {
  local prune="$1"
  echo "[GATE_VIEW_INTRAVIEW_ABC_0123] === A pure gate_view prune=${prune} ==="
  common_env
  SELECTION_POLICY="view_adaptive" \
  RUN_PREFIX="gate_view_A_dynamic_budget_only" \
  PRUNE_RATES="${prune}" \
  GATE_CHECKPOINT="${V3MIX_GATE}" \
  ENABLE_REDUNDANCY="0" ENABLE_VIEW_COMPLEMENT="1" ENABLE_SEMANTIC_ANCHOR="0" \
  SEMANTIC_ANCHOR_RATIO="0.0" SEMANTIC_IOU_THRESHOLD="-1.0" \
  bash causal_pruning/scripts/run_action_causal_set_online_eval_4gpu.sh
}

run_b() {
  local prune="$1"
  echo "[GATE_VIEW_INTRAVIEW_ABC_0123] === B gate_view + evidence_soft intra-view prune=${prune} ==="
  common_env
  SELECTION_POLICY="guarded" \
  GUARDED_BASE_BUDGET_POLICY="view_adaptive" \
  RUN_PREFIX="gate_view_B_evidence_intraview" \
  PRUNE_RATES="${prune}" \
  GATE_CHECKPOINT="${V3MIX_GATE}" \
  RISK_MODE="evidence_soft" RISK_ACTIVE_THRESHOLD="0.0" \
  ENABLE_REDUNDANCY="1" ENABLE_VIEW_COMPLEMENT="0" ENABLE_SEMANTIC_ANCHOR="1" \
  bash causal_pruning/scripts/run_action_causal_set_online_eval_4gpu.sh
}

run_c() {
  local prune="$1"
  echo "[GATE_VIEW_INTRAVIEW_ABC_0123] === C gate_view + RiskHead intra-view prune=${prune} ==="
  common_env
  SELECTION_POLICY="guarded" \
  GUARDED_BASE_BUDGET_POLICY="view_adaptive" \
  RUN_PREFIX="gate_view_C_risk_intraview" \
  PRUNE_RATES="${prune}" \
  GATE_CHECKPOINT="${V3MIX_GATE}" \
  RISK_MODE="learned" RISK_HEAD_CHECKPOINT="${RISK_HEAD}" RISK_ACTIVE_THRESHOLD="0.0" \
  ENABLE_REDUNDANCY="1" ENABLE_VIEW_COMPLEMENT="0" ENABLE_SEMANTIC_ANCHOR="1" \
  bash causal_pruning/scripts/run_action_causal_set_online_eval_4gpu.sh
}

for prune in ${PRUNE_RATES}; do
  run_a "${prune}"
  run_b "${prune}"
  run_c "${prune}"
done

echo "[GATE_VIEW_INTRAVIEW_ABC_0123] $(date -Is) ALL DONE"
