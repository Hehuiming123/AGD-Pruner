#!/usr/bin/env bash
set -euo pipefail

# Wait until current GPU 4-7 online evaluations finish, then run VLA-Pruner
# from the freshly cloned official source tree.

ROOT="."
cd "${ROOT}"

source ~/miniconda3/bin/activate openvla-oft
export PYTHONUNBUFFERED=1

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/vla_pruner_source_official_after_4567_${STAMP}}"
LOG_DIR="${PIPELINE_DIR}/logs"
mkdir -p "${LOG_DIR}"
echo $$ > "${PIPELINE_DIR}/watcher.pid"
exec > >(tee -a "${PIPELINE_DIR}/watcher.log") 2>&1

GPU_IDS="${GPU_IDS:-4 5 6 7}"
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5}"
WAIT_INTERVAL_S="${WAIT_INTERVAL_S:-120}"
POST_IDLE_GRACE_S="${POST_IDLE_GRACE_S:-180}"

has_4567_jobs() {
  # Current experiments on 4-7 may be either our server-client stack or an
  # official run_libero_eval.py process. Wait for both kinds.
  ps -eo args | rg -q "server_pruning_policy\\.py .*--port (20840|20841|20842|20843)|eval_libero_http\\.py .*127\\.0\\.0\\.1:(20840|20841|20842|20843)|experiments/robot/libero/[r]un_libero_eval\\.py"
}

echo "[WATCH_VLA_PRUNER_SOURCE] $(date -Is) start"
echo "[WATCH_VLA_PRUNER_SOURCE] PIPELINE_DIR=${PIPELINE_DIR}"
echo "[WATCH_VLA_PRUNER_SOURCE] waiting for current 4-7 eval jobs"
echo "[WATCH_VLA_PRUNER_SOURCE] GPU_IDS=${GPU_IDS} PRUNE_RATES=${PRUNE_RATES}"

while has_4567_jobs; do
  echo "[WATCH_VLA_PRUNER_SOURCE] $(date -Is) 4-7 still busy; sleeping ${WAIT_INTERVAL_S}s"
  sleep "${WAIT_INTERVAL_S}"
done

echo "[WATCH_VLA_PRUNER_SOURCE] $(date -Is) no 4-7 eval jobs detected; grace ${POST_IDLE_GRACE_S}s"
sleep "${POST_IDLE_GRACE_S}"

if has_4567_jobs; then
  echo "[WATCH_VLA_PRUNER_SOURCE] jobs reappeared during grace period; continue waiting"
  while has_4567_jobs; do
    echo "[WATCH_VLA_PRUNER_SOURCE] $(date -Is) 4-7 busy again; sleeping ${WAIT_INTERVAL_S}s"
    sleep "${WAIT_INTERVAL_S}"
  done
fi

echo "[WATCH_VLA_PRUNER_SOURCE] $(date -Is) launching official-source VLA-Pruner"
GPU_IDS="${GPU_IDS}" \
PRUNE_RATES="${PRUNE_RATES}" \
PIPELINE_DIR="${PIPELINE_DIR}/source_official" \
bash causal_pruning/scripts/run_vla_pruner_source_official_4gpu.sh

echo "[WATCH_VLA_PRUNER_SOURCE] $(date -Is) ALL DONE"
