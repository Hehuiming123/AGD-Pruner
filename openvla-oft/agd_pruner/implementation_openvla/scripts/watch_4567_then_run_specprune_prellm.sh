#!/usr/bin/env bash
set -euo pipefail

# Wait for current GPU 4-7 online jobs, then run SpecPrune-VLA-style pre-LLM
# training-free evaluation on the same GPUs.

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/specprune_prellm_after_4567_${STAMP}}"
EVAL_ROOT="${EVAL_ROOT:-outputs/specprune_prellm_after_4567_eval_${STAMP}}"
mkdir -p "${PIPELINE_DIR}/logs" "${EVAL_ROOT}"
echo $$ > "${PIPELINE_DIR}/watcher.pid"
exec > >(tee -a "${PIPELINE_DIR}/watcher.log") 2>&1

GPU_IDS="${GPU_IDS:-4 5 6 7}"
PORTS="${PORTS:-20840 20841 20842 20843}"
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5}"
WAIT_INTERVAL_S="${WAIT_INTERVAL_S:-120}"
POST_IDLE_GRACE_S="${POST_IDLE_GRACE_S:-180}"

has_4567_jobs() {
  ps -eo args | rg -q "server_pruning_policy\\.py .*--port (20840|20841|20842|20843)|eval_libero_http\\.py .*127\\.0\\.0\\.1:(20840|20841|20842|20843)|experiments/robot/libero/[r]un_libero_eval\\.py"
}

echo "[WATCH_SPECPRUNE_PRELLM] $(date -Is) start"
echo "[WATCH_SPECPRUNE_PRELLM] waiting for current 4-7 eval jobs"
echo "[WATCH_SPECPRUNE_PRELLM] GPU_IDS=${GPU_IDS} PRUNE_RATES=${PRUNE_RATES}"
while has_4567_jobs; do
  echo "[WATCH_SPECPRUNE_PRELLM] $(date -Is) 4-7 still busy; sleeping ${WAIT_INTERVAL_S}s"
  sleep "${WAIT_INTERVAL_S}"
done
echo "[WATCH_SPECPRUNE_PRELLM] $(date -Is) no 4-7 eval jobs detected; grace ${POST_IDLE_GRACE_S}s"
sleep "${POST_IDLE_GRACE_S}"
while has_4567_jobs; do
  echo "[WATCH_SPECPRUNE_PRELLM] $(date -Is) jobs reappeared; sleeping ${WAIT_INTERVAL_S}s"
  sleep "${WAIT_INTERVAL_S}"
done

echo "[WATCH_SPECPRUNE_PRELLM] $(date -Is) launching SpecPrune-VLA pre-LLM online eval"
GPU_IDS="${GPU_IDS}" \
PORTS="${PORTS}" \
PRUNE_RATES="${PRUNE_RATES}" \
METHOD="specprune_vla" \
SELECTION_POLICY="specprune_vla" \
RUN_PREFIX="openvla_oft_specprune_prellm" \
EVAL_ROOT="${EVAL_ROOT}" \
PIPELINE_DIR="${PIPELINE_DIR}/online" \
TF_GLOBAL_GAMMA="${TF_GLOBAL_GAMMA:-0.85}" \
TF_GLOBAL_WEIGHT="${TF_GLOBAL_WEIGHT:-0.45}" \
TF_LOCAL_WEIGHT="${TF_LOCAL_WEIGHT:-0.40}" \
TF_DYNAMIC_WEIGHT="${TF_DYNAMIC_WEIGHT:-0.15}" \
TF_GEOMETRY_WEIGHT="${TF_GEOMETRY_WEIGHT:-0.05}" \
TF_LAMBDA_REDUNDANCY="${TF_LAMBDA_REDUNDANCY:-0.03}" \
TF_CANDIDATE_RATIO="${TF_CANDIDATE_RATIO:-2.0}" \
TF_MIN_VIEW_SHARE="${TF_MIN_VIEW_SHARE:-0.15}" \
TF_MAX_VIEW_SHARE="${TF_MAX_VIEW_SHARE:-0.85}" \
bash causal_pruning/scripts/run_training_free_selector_online_eval_4gpu.sh

echo "[WATCH_SPECPRUNE_PRELLM] $(date -Is) ALL DONE"
