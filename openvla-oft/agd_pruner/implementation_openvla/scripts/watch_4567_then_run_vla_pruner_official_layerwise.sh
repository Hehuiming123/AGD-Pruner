#!/usr/bin/env bash
set -euo pipefail

# Wait for current 4-7 server-client experiments, then run the official
# layer-internal VLA-Pruner add-oft evaluation.
#
# 中文说明：
# 这个 watcher 不会杀当前 4-7 实验；它只等待 20840-20843 的 server/client
# 全部结束，然后调用官方 add-oft 层内剪枝复现脚本。

ROOT="."
cd "${ROOT}"

source ~/miniconda3/bin/activate openvla-oft
export PYTHONUNBUFFERED=1

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/vla_pruner_official_layerwise_after_4567_${STAMP}}"
LOG_DIR="${PIPELINE_DIR}/logs"
mkdir -p "${LOG_DIR}"
echo $$ > "${PIPELINE_DIR}/watcher.pid"
exec > >(tee -a "${PIPELINE_DIR}/watcher.log") 2>&1

PORTS="${PORTS:-20840 20841 20842 20843}"
GPU_IDS="${GPU_IDS:-4 5 6 7}"
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5}"
WAIT_INTERVAL_S="${WAIT_INTERVAL_S:-120}"
POST_IDLE_GRACE_S="${POST_IDLE_GRACE_S:-180}"

has_4567_eval_processes() {
  local pattern
  pattern="$(printf '%s|' ${PORTS})"
  pattern="${pattern%|}"
  pgrep -af "server_pruning_policy.py .*--port (${pattern})|eval_libero_http.py .*127\\.0\\.0\\.1:(${pattern})" >/dev/null 2>&1
}

echo "[WATCH_VLA_PRUNER_LAYERWISE] $(date -Is) start"
echo "[WATCH_VLA_PRUNER_LAYERWISE] PIPELINE_DIR=${PIPELINE_DIR}"
echo "[WATCH_VLA_PRUNER_LAYERWISE] waiting ports=${PORTS}"
echo "[WATCH_VLA_PRUNER_LAYERWISE] GPU_IDS=${GPU_IDS} PRUNE_RATES=${PRUNE_RATES}"

while has_4567_eval_processes; do
  echo "[WATCH_VLA_PRUNER_LAYERWISE] $(date -Is) 4-7 still busy; sleeping ${WAIT_INTERVAL_S}s"
  sleep "${WAIT_INTERVAL_S}"
done

echo "[WATCH_VLA_PRUNER_LAYERWISE] $(date -Is) no 20840-20843 server/client detected; grace ${POST_IDLE_GRACE_S}s"
sleep "${POST_IDLE_GRACE_S}"

if has_4567_eval_processes; then
  echo "[WATCH_VLA_PRUNER_LAYERWISE] jobs reappeared during grace period; continue waiting"
  while has_4567_eval_processes; do
    echo "[WATCH_VLA_PRUNER_LAYERWISE] $(date -Is) 4-7 busy again; sleeping ${WAIT_INTERVAL_S}s"
    sleep "${WAIT_INTERVAL_S}"
  done
fi

echo "[WATCH_VLA_PRUNER_LAYERWISE] $(date -Is) launching official layerwise VLA-Pruner"
GPU_IDS="${GPU_IDS}" \
PRUNE_RATES="${PRUNE_RATES}" \
PIPELINE_DIR="${PIPELINE_DIR}/official_layerwise" \
bash causal_pruning/scripts/run_vla_pruner_official_layerwise_4gpu.sh

echo "[WATCH_VLA_PRUNER_LAYERWISE] $(date -Is) ALL DONE"
