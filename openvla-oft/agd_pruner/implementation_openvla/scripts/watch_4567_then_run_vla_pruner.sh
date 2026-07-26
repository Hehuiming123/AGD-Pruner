#!/usr/bin/env bash
set -euo pipefail

# Wait until current 4-7 online evaluation on ports 20840-20843 finishes,
# then launch official add-oft VLA-Pruner online evaluation on the same GPUs.
#
# 中文说明：
# 不杀当前 4-7 实验，只等待 20840-20843 对应的 server/client 全部结束。
# 空闲后自动跑 VLA-Pruner 官方 add-oft 对齐复现版，剪枝率顺序默认 90/70/50。

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/vla_pruner_official_after_4567_${STAMP}}"
EVAL_ROOT="${EVAL_ROOT:-outputs/vla_pruner_official_after_4567_eval_${STAMP}}"
LOG_DIR="${PIPELINE_DIR}/logs"
mkdir -p "${LOG_DIR}" "${EVAL_ROOT}"
echo $$ > "${PIPELINE_DIR}/watcher.pid"
exec > >(tee -a "${PIPELINE_DIR}/watcher.log") 2>&1

GPU_IDS="${GPU_IDS:-4 5 6 7}"
PORTS="${PORTS:-20840 20841 20842 20843}"
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5}"
WAIT_INTERVAL_S="${WAIT_INTERVAL_S:-120}"
POST_IDLE_GRACE_S="${POST_IDLE_GRACE_S:-180}"

echo "[WATCH_VLA_PRUNER] $(date -Is) start"
echo "[WATCH_VLA_PRUNER] PIPELINE_DIR=${PIPELINE_DIR}"
echo "[WATCH_VLA_PRUNER] EVAL_ROOT=${EVAL_ROOT}"
echo "[WATCH_VLA_PRUNER] waiting ports=${PORTS}"
echo "[WATCH_VLA_PRUNER] GPU_IDS=${GPU_IDS} PRUNE_RATES=${PRUNE_RATES}"

has_4567_eval_processes() {
  local pattern
  pattern="$(printf '%s|' ${PORTS})"
  pattern="${pattern%|}"
  pgrep -af "server_pruning_policy.py .*--port (${pattern})|eval_libero_http.py .*127\\.0\\.0\\.1:(${pattern})" >/dev/null 2>&1
}

echo "[WATCH_VLA_PRUNER] waiting for current 4-7 online jobs to finish..."
while has_4567_eval_processes; do
  echo "[WATCH_VLA_PRUNER] $(date -Is) 4-7 still busy; sleeping ${WAIT_INTERVAL_S}s"
  sleep "${WAIT_INTERVAL_S}"
done

echo "[WATCH_VLA_PRUNER] $(date -Is) no 20840-20843 server/client detected; grace ${POST_IDLE_GRACE_S}s"
sleep "${POST_IDLE_GRACE_S}"
if has_4567_eval_processes; then
  echo "[WATCH_VLA_PRUNER] jobs reappeared during grace period; continue waiting"
  while has_4567_eval_processes; do
    echo "[WATCH_VLA_PRUNER] $(date -Is) 4-7 busy again; sleeping ${WAIT_INTERVAL_S}s"
    sleep "${WAIT_INTERVAL_S}"
  done
fi

echo "[WATCH_VLA_PRUNER] $(date -Is) launching VLA-Pruner online eval"
GPU_IDS="${GPU_IDS}" \
PORTS="${PORTS}" \
PRUNE_RATES="${PRUNE_RATES}" \
EVAL_ROOT="${EVAL_ROOT}" \
PIPELINE_DIR="${PIPELINE_DIR}/online" \
RUN_PREFIX="openvla_oft_vla_pruner" \
bash causal_pruning/scripts/run_vla_pruner_online_eval_4gpu.sh

echo "[WATCH_VLA_PRUNER] $(date -Is) ALL DONE"
