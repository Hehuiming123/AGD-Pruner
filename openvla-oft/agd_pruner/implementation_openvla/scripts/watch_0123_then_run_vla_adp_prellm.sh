#!/usr/bin/env bash
set -euo pipefail

# Wait for current GPU 0-3 online jobs, then run VLA-ADP-style pre-LLM
# training-free evaluation on the same GPUs.

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/vla_adp_prellm_after_0123_${STAMP}}"
EVAL_ROOT="${EVAL_ROOT:-outputs/vla_adp_prellm_after_0123_eval_${STAMP}}"
mkdir -p "${PIPELINE_DIR}/logs" "${EVAL_ROOT}"
echo $$ > "${PIPELINE_DIR}/watcher.pid"
exec > >(tee -a "${PIPELINE_DIR}/watcher.log") 2>&1

GPU_IDS="${GPU_IDS:-0 1 2 3}"
PORTS="${PORTS:-20940 20941 20942 20943}"
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5 0.3}"
WAIT_INTERVAL_S="${WAIT_INTERVAL_S:-120}"
POST_IDLE_GRACE_S="${POST_IDLE_GRACE_S:-180}"

has_0123_eval_processes() {
  local pattern
  pattern="$(printf '%s|' ${PORTS})"
  pattern="${pattern%|}"
  pgrep -af "server_pruning_policy.py .*--port (${pattern})|eval_libero_http.py .*127\\.0\\.0\\.1:(${pattern})" >/dev/null 2>&1
}

echo "[WATCH_VLA_ADP_PRELLM] $(date -Is) start"
echo "[WATCH_VLA_ADP_PRELLM] waiting ports=${PORTS}"
echo "[WATCH_VLA_ADP_PRELLM] GPU_IDS=${GPU_IDS} PRUNE_RATES=${PRUNE_RATES}"
while has_0123_eval_processes; do
  echo "[WATCH_VLA_ADP_PRELLM] $(date -Is) 0-3 still busy; sleeping ${WAIT_INTERVAL_S}s"
  sleep "${WAIT_INTERVAL_S}"
done
echo "[WATCH_VLA_ADP_PRELLM] $(date -Is) no 0-3 eval jobs detected; grace ${POST_IDLE_GRACE_S}s"
sleep "${POST_IDLE_GRACE_S}"
while has_0123_eval_processes; do
  echo "[WATCH_VLA_ADP_PRELLM] $(date -Is) jobs reappeared; sleeping ${WAIT_INTERVAL_S}s"
  sleep "${WAIT_INTERVAL_S}"
done

echo "[WATCH_VLA_ADP_PRELLM] $(date -Is) launching VLA-ADP pre-LLM online eval"
GPU_IDS="${GPU_IDS}" \
PORTS="${PORTS}" \
PRUNE_RATES="${PRUNE_RATES}" \
METHOD="vla_adp" \
SELECTION_POLICY="vla_adp" \
RUN_PREFIX="openvla_oft_vla_adp_prellm" \
EVAL_ROOT="${EVAL_ROOT}" \
PIPELINE_DIR="${PIPELINE_DIR}/online" \
TF_SEMANTIC_WEIGHT="${TF_SEMANTIC_WEIGHT:-0.65}" \
TF_DYNAMIC_WEIGHT="${TF_DYNAMIC_WEIGHT:-0.35}" \
TF_SPEED_THRESHOLD="${TF_SPEED_THRESHOLD:-0.03}" \
TF_SPEED_SCALE="${TF_SPEED_SCALE:-20.0}" \
TF_MIN_VIEW_SHARE="${TF_MIN_VIEW_SHARE:-0.15}" \
TF_MAX_VIEW_SHARE="${TF_MAX_VIEW_SHARE:-0.85}" \
bash causal_pruning/scripts/run_training_free_selector_online_eval_4gpu.sh

echo "[WATCH_VLA_ADP_PRELLM] $(date -Is) ALL DONE"
