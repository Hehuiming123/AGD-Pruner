#!/usr/bin/env bash
set -u

ROOT="."
cd "${ROOT}" || exit 1
source ~/miniconda3/bin/activate openvla-oft

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/vla_pruner_prellm_after_0123_${STAMP}}"
EVAL_ROOT="${EVAL_ROOT:-outputs/vla_pruner_prellm_after_0123_eval_${STAMP}}"
mkdir -p "${PIPELINE_DIR}/logs" "${EVAL_ROOT}"
echo $$ > "${PIPELINE_DIR}/watcher.pid"

ports=(20940 20941 20942 20943)

log() {
  echo "[WATCH_PORTS_VLA_PRUNER_PRELLM] $(date -Is) $*" | tee -a "${PIPELINE_DIR}/watcher.log"
}

any_port_busy() {
  local port
  for port in "${ports[@]}"; do
    if fuser -n tcp "${port}" >/dev/null 2>&1; then
      return 0
    fi
  done
  return 1
}

log "waiting for 0-3 ports: ${ports[*]}"
log "target PIPELINE_DIR=${PIPELINE_DIR}"
log "target EVAL_ROOT=${EVAL_ROOT}"

while any_port_busy; do
  busy=""
  for p in "${ports[@]}"; do
    pids="$(fuser -n tcp "$p" 2>/dev/null | xargs echo)"
    if [[ -n "${pids}" ]]; then
      busy="${busy} port${p}:${pids}"
    fi
  done
  log "ports busy: ${busy:-unknown}; sleeping 120s"
  sleep 120
done

log "ports are idle; launching VLA-Pruner-style pre-LLM baseline"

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
status=$?
log "finished with status=${status}"
exit "${status}"
