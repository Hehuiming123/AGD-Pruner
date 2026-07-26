#!/usr/bin/env bash
set -euo pipefail

# Wait for the current 0-3 GPU online evaluation to finish, then run the
# VLA-Pruner-style pre-LLM token-removal baseline with the same server-client
# LIBERO protocol used by VLA-ADP / SpecPrune / VLA-Cache.

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
WAIT_PATTERN="${WAIT_PATTERN:-vla_adp_prellm_after_0123|openvla_oft_vla_adp_prellm_vla_adp}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/vla_pruner_prellm_after_0123_${STAMP}}"
EVAL_ROOT="${EVAL_ROOT:-outputs/vla_pruner_prellm_after_0123_eval_${STAMP}}"
mkdir -p "${PIPELINE_DIR}/logs" "${EVAL_ROOT}"
echo $$ > "${PIPELINE_DIR}/watcher.pid"

ports=(20940 20941 20942 20943)

ports_busy() {
  local port
  for port in "${ports[@]}"; do
    if fuser -n tcp "${port}" >/dev/null 2>&1; then
      return 0
    fi
  done
  return 1
}

pattern_alive() {
  pgrep -f "${WAIT_PATTERN}" >/dev/null 2>&1
}

{
  echo "[WATCH_VLA_PRUNER_PRELLM] $(date -Is) waiting for 0-3 current jobs"
  echo "[WATCH_VLA_PRUNER_PRELLM] WAIT_PATTERN=${WAIT_PATTERN}"
  echo "[WATCH_VLA_PRUNER_PRELLM] target PIPELINE_DIR=${PIPELINE_DIR}"
  echo "[WATCH_VLA_PRUNER_PRELLM] target EVAL_ROOT=${EVAL_ROOT}"
} | tee -a "${PIPELINE_DIR}/watcher.log"

while ports_busy || pattern_alive; do
  echo "[WATCH_VLA_PRUNER_PRELLM] $(date -Is) still busy; sleeping 120s" | tee -a "${PIPELINE_DIR}/watcher.log"
  sleep 120
done

echo "[WATCH_VLA_PRUNER_PRELLM] $(date -Is) 0-3 idle; launching VLA-Pruner-style pre-LLM baseline" | tee -a "${PIPELINE_DIR}/watcher.log"

METHOD="vla_pruner" \
SELECTION_POLICY="vla_pruner" \
RUN_PREFIX="openvla_oft_vla_pruner_prellm" \
EVAL_ROOT="${EVAL_ROOT}" \
PIPELINE_DIR="${PIPELINE_DIR}/online" \
GPU_IDS="0 1 2 3" \
PORTS="20940 20941 20942 20943" \
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5 0.3}" \
NUM_TRIALS="${NUM_TRIALS:-50}" \
bash causal_pruning/scripts/run_training_free_selector_online_eval_4gpu.sh

echo "[WATCH_VLA_PRUNER_PRELLM] $(date -Is) finished" | tee -a "${PIPELINE_DIR}/watcher.log"
