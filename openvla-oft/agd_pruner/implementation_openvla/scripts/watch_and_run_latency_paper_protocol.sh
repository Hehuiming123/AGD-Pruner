#!/usr/bin/env bash
set -euo pipefail

ROOT="."
cd "${ROOT}"

GPU_IDS="${GPU_IDS:-0 1 2 3 4 5 6 7}"
GPU_IDLE_MEM_MB="${GPU_IDLE_MEM_MB:-1024}"
GPU_IDLE_POLL_S="${GPU_IDLE_POLL_S:-300}"
GPU_IDLE_STABLE_POLLS="${GPU_IDLE_STABLE_POLLS:-2}"
PIPELINE_STAMP="${PIPELINE_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/latency_paper_protocol_${PIPELINE_STAMP}}"
mkdir -p "${PIPELINE_DIR}/logs"

exec > >(tee -a "${PIPELINE_DIR}/watcher.log") 2>&1

echo "[LATENCY-WATCH] start $(date -Is)"
echo "[LATENCY-WATCH] wait GPUs=${GPU_IDS} mem<=${GPU_IDLE_MEM_MB}MiB stable_polls=${GPU_IDLE_STABLE_POLLS}"
echo "[LATENCY-WATCH] pipeline dir=${PIPELINE_DIR}"

all_idle_once() {
  local ok=1
  for gpu in ${GPU_IDS}; do
    local used
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${gpu}" | head -1 | tr -d ' ' || echo 999999)"
    if ! [[ "${used}" =~ ^[0-9]+$ ]] || (( used > GPU_IDLE_MEM_MB )); then
      ok=0
    fi
    printf "[LATENCY-WATCH] gpu%s=%sMiB " "${gpu}" "${used}"
  done
  printf "\n"
  [[ "${ok}" == "1" ]]
}

stable=0
while true; do
  if all_idle_once; then
    stable=$((stable + 1))
    echo "[LATENCY-WATCH] idle poll ${stable}/${GPU_IDLE_STABLE_POLLS}"
    if (( stable >= GPU_IDLE_STABLE_POLLS )); then
      break
    fi
  else
    stable=0
  fi
  sleep "${GPU_IDLE_POLL_S}"
done

echo "[LATENCY-WATCH] all GPUs idle; launching benchmark on GPU_ID=${GPU_ID:-0} at $(date -Is)"
PIPELINE_DIR="${PIPELINE_DIR}" \
  bash causal_pruning/scripts/run_latency_paper_protocol_single_gpu.sh

echo "[LATENCY-WATCH] benchmark finished $(date -Is)"
