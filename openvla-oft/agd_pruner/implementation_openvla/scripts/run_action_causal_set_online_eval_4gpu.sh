#!/usr/bin/env bash
set -euo pipefail

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

VERSION="${VERSION:-v1}"
METHOD="${METHOD:-gate}"
GATE_CHECKPOINT="${GATE_CHECKPOINT:?GATE_CHECKPOINT is required}"
EVAL_ROOT="${EVAL_ROOT:-outputs/action_causal_set_distill_online_eval}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/action_causal_set_distill_pipeline}"
RUN_PREFIX="${RUN_PREFIX:-action_causal_set_gate}"
FULL_BASELINE_ROOT="${FULL_BASELINE_ROOT:-eval_outputs}"
NUM_TRIALS="${NUM_TRIALS:-50}"
PRUNE_RATES="${PRUNE_RATES:-0.3 0.5 0.7 0.9}"
SUITES=(libero_spatial libero_object libero_goal libero_10)
GPU_IDS=(${GPU_IDS:-0 1 2 3})
PORTS=(${PORTS:-18780 18781 18782 18783})

mkdir -p "${EVAL_ROOT}" "${PIPELINE_DIR}/logs"

if [[ "${#GPU_IDS[@]}" -ne 4 || "${#PORTS[@]}" -ne 4 ]]; then
  echo "[ONLINE][ERROR] GPU_IDS and PORTS must each contain 4 entries." >&2
  exit 2
fi

wait_server() {
  local port="$1"
  local timeout_s="${2:-900}"
  local start
  start=$(date +%s)
  while true; do
    if python - <<PY >/dev/null 2>&1
import requests
requests.get("http://127.0.0.1:${port}/metadata", timeout=5).raise_for_status()
PY
    then
      return 0
    fi
    if (( $(date +%s) - start > timeout_s )); then
      echo "[ONLINE][ERROR] timeout waiting for server port ${port}" >&2
      return 1
    fi
    sleep 10
  done
}

check_server_metadata() {
  local port="$1"
  local prune="$2"
  python - <<PY
import math
import requests
meta = requests.get("http://127.0.0.1:${port}/metadata", timeout=30).json()
if meta.get("method") != "${METHOD}" or not math.isclose(float(meta.get("prune_rate", -999)), float("${prune}"), abs_tol=1e-6):
    raise SystemExit(f"metadata mismatch on port ${port}: {meta}")
print(f"[ONLINE] verified port ${port}: {meta.get('method')} prune={meta.get('prune_rate')}")
PY
}

kill_port_server() {
  local port="$1"
  local pids
  pids="$(pgrep -f "server_pruning_policy.py.*--port ${port}" || true)"
  if [[ -n "${pids}" ]]; then
    echo "[ONLINE] killing stale server(s) on port ${port}: ${pids}"
    kill ${pids} >/dev/null 2>&1 || true
    sleep 5
    pids="$(pgrep -f "server_pruning_policy.py.*--port ${port}" || true)"
    if [[ -n "${pids}" ]]; then
      kill -9 ${pids} >/dev/null 2>&1 || true
      sleep 2
    fi
  fi
}

reuse_full_baseline() {
  for suite in "${SUITES[@]}"; do
    local src="${FULL_BASELINE_ROOT}/${suite}"
    local dst="${EVAL_ROOT}/${RUN_PREFIX}_full_${suite}_50x10tasks"
    if [[ -f "${dst}/summary.json" ]]; then
      continue
    fi
    if [[ -f "${src}/summary.json" ]]; then
      mkdir -p "${dst}"
      cp "${src}/summary.json" "${dst}/summary.json"
      [[ -f "${src}/episodes.jsonl" ]] && cp "${src}/episodes.jsonl" "${dst}/episodes.jsonl"
      python - <<PY
import json
from pathlib import Path
Path("${dst}/baseline_reuse.json").write_text(json.dumps({
  "source": "${src}",
  "note": "Reused existing OpenVLA-OFT full baseline for Action-Causal Set Distillation eval."
}, indent=2) + "\n")
PY
    else
      echo "[ONLINE][WARN] missing full baseline ${src}/summary.json"
    fi
  done
}

run_prune_group() {
  local prune="$1"
  local tag
  tag="$(awk -v p="${prune}" 'BEGIN { printf "%02d", int(p * 100 + 0.5) }')"
  local server_pids=()
  local client_pids=()
  echo "[ONLINE] $(date -Is) RUN_PREFIX=${RUN_PREFIX} prune=${prune}"
  for port in "${PORTS[@]}"; do
    kill_port_server "${port}"
  done

  for i in "${!SUITES[@]}"; do
    local suite="${SUITES[$i]}"
    local gpu="${GPU_IDS[$i]}"
    local port="${PORTS[$i]}"
    local run_name="${RUN_PREFIX}_${METHOD}_${suite}_prune${tag}_50x10tasks"
    if [[ -f "${EVAL_ROOT}/${run_name}/summary.json" ]]; then
      echo "[ONLINE] skip existing ${run_name}"
      continue
    fi
    VERSION="${VERSION}" SUITE="${suite}" METHOD="${METHOD}" PRUNE_RATE="${prune}" GPU_ID="${gpu}" PORT="${port}" \
      GATE_CHECKPOINT="${GATE_CHECKPOINT}" \
      RISK_HEAD_CHECKPOINT="${RISK_HEAD_CHECKPOINT:-}" \
      SELECTION_POLICY="${SELECTION_POLICY:-topk}" \
      GUARDED_BASE_BUDGET_POLICY="${GUARDED_BASE_BUDGET_POLICY:-per_camera}" \
      RISK_MODE="${RISK_MODE:-prune_rate}" \
      RISK_ACTIVE_THRESHOLD="${RISK_ACTIVE_THRESHOLD:-0.50}" \
      RISK_SCALE_BY_PRUNE="${RISK_SCALE_BY_PRUNE:-0}" \
      RISK_PRUNE_REFERENCE="${RISK_PRUNE_REFERENCE:-0.70}" \
      RISK_PRUNE_POWER="${RISK_PRUNE_POWER:-2.0}" \
      RISK_MODULE_ACTIVE_THRESHOLD="${RISK_MODULE_ACTIVE_THRESHOLD:-0.20}" \
      GUARDED_TAIL_REPAIR="${GUARDED_TAIL_REPAIR:-0}" \
      TAIL_SEED_RATIO_LOW="${TAIL_SEED_RATIO_LOW:-0.95}" \
      TAIL_SEED_RATIO_HIGH="${TAIL_SEED_RATIO_HIGH:-0.70}" \
      TAIL_MAX_REPLACE_LOW="${TAIL_MAX_REPLACE_LOW:-0.02}" \
      TAIL_MAX_REPLACE_HIGH="${TAIL_MAX_REPLACE_HIGH:-0.15}" \
      HYBRID_TAIL_REPAIR="${HYBRID_TAIL_REPAIR:-0}" \
      HYBRID_TAIL_SEED_RATIO_LOW="${HYBRID_TAIL_SEED_RATIO_LOW:-0.98}" \
      HYBRID_TAIL_SEED_RATIO_HIGH="${HYBRID_TAIL_SEED_RATIO_HIGH:-0.82}" \
      HYBRID_TAIL_MAX_REPLACE_LOW="${HYBRID_TAIL_MAX_REPLACE_LOW:-0.01}" \
      HYBRID_TAIL_MAX_REPLACE_HIGH="${HYBRID_TAIL_MAX_REPLACE_HIGH:-0.10}" \
      ENABLE_REDUNDANCY="${ENABLE_REDUNDANCY:-1}" \
      ENABLE_VIEW_COMPLEMENT="${ENABLE_VIEW_COMPLEMENT:-1}" \
      ENABLE_SEMANTIC_ANCHOR="${ENABLE_SEMANTIC_ANCHOR:-1}" \
      VIEW_MIN_BUDGET_SHARE="${VIEW_MIN_BUDGET_SHARE:-0.40}" \
      VIEW_MAX_BUDGET_SHARE="${VIEW_MAX_BUDGET_SHARE:-0.60}" \
      REDUNDANCY_MODE="${REDUNDANCY_MODE:-spatial_nms}" \
      LAMBDA_REDUNDANCY="${LAMBDA_REDUNDANCY:-0.035}" \
      CANDIDATE_RATIO="${CANDIDATE_RATIO:-1.5}" \
      CONDITIONAL_SPATIAL_THRESHOLD="${CONDITIONAL_SPATIAL_THRESHOLD:-0.25}" \
      SEMANTIC_ANCHOR_RATIO="${SEMANTIC_ANCHOR_RATIO:-0.04}" \
      SEMANTIC_IOU_THRESHOLD="${SEMANTIC_IOU_THRESHOLD:-0.25}" \
      CONDITIONAL_MIN_PRUNE_FOR_SAFEGUARD="${CONDITIONAL_MIN_PRUNE_FOR_SAFEGUARD:-0.0}" \
      CONDITIONAL_MIN_PRUNE_FOR_SEMANTIC="${CONDITIONAL_MIN_PRUNE_FOR_SEMANTIC:-0.0}" \
      ENABLE_STRUCTURE_REPAIR="${ENABLE_STRUCTURE_REPAIR:-0}" \
      STRUCTURE_MIN_PRUNE_RATE="${STRUCTURE_MIN_PRUNE_RATE:-0.85}" \
      STRUCTURE_SEED_RATIO_LOW="${STRUCTURE_SEED_RATIO_LOW:-0.92}" \
      STRUCTURE_SEED_RATIO_HIGH="${STRUCTURE_SEED_RATIO_HIGH:-0.74}" \
      STRUCTURE_MAX_REPLACE_LOW="${STRUCTURE_MAX_REPLACE_LOW:-0.04}" \
      STRUCTURE_MAX_REPLACE_HIGH="${STRUCTURE_MAX_REPLACE_HIGH:-0.18}" \
      STRUCTURE_NEIGHBOR_RADIUS="${STRUCTURE_NEIGHBOR_RADIUS:-1}" \
      STRUCTURE_SEED_TOP_RATIO="${STRUCTURE_SEED_TOP_RATIO:-0.45}" \
      STRUCTURE_CONTEXT_WEIGHT="${STRUCTURE_CONTEXT_WEIGHT:-0.55}" \
      STRUCTURE_SCORE_WEIGHT="${STRUCTURE_SCORE_WEIGHT:-0.45}" \
      ENABLE_PHASE_CONFIDENCE_REPAIR="${ENABLE_PHASE_CONFIDENCE_REPAIR:-0}" \
      PHASE_MIN_PRUNE_RATE="${PHASE_MIN_PRUNE_RATE:-0.85}" \
      PHASE_CONF_LOW_THRESHOLD="${PHASE_CONF_LOW_THRESHOLD:-0.42}" \
      PHASE_CONF_HIGH_THRESHOLD="${PHASE_CONF_HIGH_THRESHOLD:-0.62}" \
      PHASE_DIVERSITY_GRID="${PHASE_DIVERSITY_GRID:-4}" \
      PHASE_CANDIDATE_POOL_RATIO="${PHASE_CANDIDATE_POOL_RATIO:-3.0}" \
      PHASE_DIVERSITY_REPLACE_LOW="${PHASE_DIVERSITY_REPLACE_LOW:-0.04}" \
      PHASE_DIVERSITY_REPLACE_HIGH="${PHASE_DIVERSITY_REPLACE_HIGH:-0.18}" \
      PHASE_WRIST_CAM_ID="${PHASE_WRIST_CAM_ID:--1}" \
      PHASE_WRIST_MIN_APPROACH="${PHASE_WRIST_MIN_APPROACH:-0.40}" \
      PHASE_WRIST_MIN_GRASP="${PHASE_WRIST_MIN_GRASP:-0.55}" \
      PHASE_WRIST_MIN_TRANSPORT="${PHASE_WRIST_MIN_TRANSPORT:-0.48}" \
      PHASE_WRIST_MIN_PLACE="${PHASE_WRIST_MIN_PLACE:-0.46}" \
      PHASE_WRIST_MAX="${PHASE_WRIST_MAX:-0.68}" \
      PHASE_PROGRESS_DENOMINATOR="${PHASE_PROGRESS_DENOMINATOR:-200.0}" \
      PHASE_GRIPPER_DELTA_THRESHOLD="${PHASE_GRIPPER_DELTA_THRESHOLD:-0.08}" \
      PHASE_EEF_SPEED_THRESHOLD="${PHASE_EEF_SPEED_THRESHOLD:-0.004}" \
      bash causal_pruning/scripts/start_pruning_policy_server.sh \
      > "${PIPELINE_DIR}/logs/${run_name}_server.log" 2>&1 &
    server_pids+=("$!")
  done

  for i in "${!SUITES[@]}"; do
    local suite="${SUITES[$i]}"
    local port="${PORTS[$i]}"
    local run_name="${RUN_PREFIX}_${METHOD}_${suite}_prune${tag}_50x10tasks"
    if [[ -f "${EVAL_ROOT}/${run_name}/summary.json" ]]; then
      continue
    fi
    wait_server "${port}" 900
    check_server_metadata "${port}" "${prune}"
    VERSION="${VERSION}" SUITE="${suite}" SERVER="http://127.0.0.1:${port}" NUM_TRIALS="${NUM_TRIALS}" \
      OUTPUT_DIR="${EVAL_ROOT}" RUN_NAME="${run_name}" \
      bash causal_pruning/scripts/run_libero_http_eval.sh \
      > "${PIPELINE_DIR}/logs/${run_name}_client.log" 2>&1 &
    client_pids+=("$!")
  done

  local status=0
  for pid in "${client_pids[@]}"; do
    wait "${pid}" || status=1
  done
  for pid in "${server_pids[@]}"; do
    kill "${pid}" >/dev/null 2>&1 || true
  done
  for port in "${PORTS[@]}"; do
    kill_port_server "${port}"
  done
  return "${status}"
}

reuse_full_baseline
for prune in ${PRUNE_RATES}; do
  run_prune_group "${prune}"
done

python causal_pruning/common/compare_online_results.py \
  --eval_root "${EVAL_ROOT}" \
  --run_prefix "${RUN_PREFIX}" \
  --version_name "${RUN_PREFIX}" \
  --output_csv "${PIPELINE_DIR}/${RUN_PREFIX}_online_detail.csv" \
  --output_aggregate_csv "${PIPELINE_DIR}/${RUN_PREFIX}_online_aggregate.csv" \
  --output_md "${PIPELINE_DIR}/${RUN_PREFIX}_online_comparison.md" \
  > "${PIPELINE_DIR}/logs/${RUN_PREFIX}_compare_online_results.log" 2>&1 || true

echo "[ONLINE] done ${RUN_PREFIX}: ${PIPELINE_DIR}/${RUN_PREFIX}_online_comparison.md"
