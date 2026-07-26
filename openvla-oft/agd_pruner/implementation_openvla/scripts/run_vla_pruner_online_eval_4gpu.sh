#!/usr/bin/env bash
set -euo pipefail

# Official VLA-Pruner OpenVLA-OFT-style training-free online evaluation on 4 GPUs.
#
# This script follows the official add-oft branch implementation:
#   https://github.com/MINT-SJTU/VLA-Pruner/tree/main/src/openvla-oft
#
# Official configuration:
#   --use_vla_pruner True
#   --fastv_k 3
#   --vla_pruner_layer 15
#   --vla_pruner_mode semantic_action
#
# The selector uses layer-k attention, semantic/prefill top-k, action-slot
# top-k, their union, and the official greedy redundancy minimization per image
# span.  We run it inside our server-client LIBERO harness for identical
# environment/checkpoint/task handling.
#
# 中文说明：
# 中文说明：
# 这是按照官方 add-oft 分支的 VLA-Pruner 逻辑复现的在线测评脚本。
# 之前的 proxy 版本只用了特征/语义代理；这个版本改为官方 attention
# semantic-action selector，并保留同一套 LIBERO server-client 测评环境。

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

VERSION="${VERSION:-v1}"
METHOD="${METHOD:-vla_pruner}"
SELECTION_POLICY="${SELECTION_POLICY:-official_vla_pruner}"
EVAL_ROOT="${EVAL_ROOT:-outputs/vla_pruner_openvla_oft_online_eval}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/vla_pruner_openvla_oft_online_eval_pipeline}"
RUN_PREFIX="${RUN_PREFIX:-openvla_oft_vla_pruner}"
FULL_BASELINE_ROOT="${FULL_BASELINE_ROOT:-eval_outputs}"
NUM_TRIALS="${NUM_TRIALS:-50}"
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5}"
SUITES=(libero_spatial libero_object libero_goal libero_10)
GPU_IDS=(${GPU_IDS:-4 5 6 7})
PORTS=(${PORTS:-20840 20841 20842 20843})

# VLA-Pruner-style selector parameters.  These names are shared with
# start_pruning_policy_server.sh and server_pruning_policy.py.
TF_TEMPORAL_GAMMA="${TF_TEMPORAL_GAMMA:-0.80}"
TF_SEMANTIC_WEIGHT="${TF_SEMANTIC_WEIGHT:-0.50}"
TF_ACTION_WEIGHT="${TF_ACTION_WEIGHT:-0.50}"
TF_FASTV_K="${TF_FASTV_K:-3}"
TF_VLA_PRUNER_LAYER="${TF_VLA_PRUNER_LAYER:-15}"
TF_AV_HIST_W="${TF_AV_HIST_W:-3}"
TF_LAMBDA_REDUNDANCY="${TF_LAMBDA_REDUNDANCY:-0.05}"
TF_CANDIDATE_RATIO="${TF_CANDIDATE_RATIO:-2.0}"
TF_MIN_VIEW_SHARE="${TF_MIN_VIEW_SHARE:-0.0}"
TF_MAX_VIEW_SHARE="${TF_MAX_VIEW_SHARE:-1.0}"

mkdir -p "${EVAL_ROOT}" "${PIPELINE_DIR}/logs"
echo $$ > "${PIPELINE_DIR}/pipeline.pid"

if [[ "${#GPU_IDS[@]}" -ne 4 || "${#PORTS[@]}" -ne 4 ]]; then
  echo "[VLA_PRUNER][ERROR] GPU_IDS and PORTS must each contain 4 entries." >&2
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
      echo "[VLA_PRUNER][ERROR] timeout waiting for server port ${port}" >&2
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
print(f"[VLA_PRUNER] verified port ${port}: {meta.get('method')} prune={meta.get('prune_rate')}")
PY
}

kill_port_server() {
  local port="$1"
  local pids
  pids="$(pgrep -f "server_pruning_policy.py.*--port ${port}" || true)"
  if [[ -n "${pids}" ]]; then
    echo "[VLA_PRUNER] killing stale server(s) on port ${port}: ${pids}"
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
  "note": "Reused existing OpenVLA-OFT full baseline for VLA-Pruner eval."
}, indent=2) + "\n")
PY
    else
      echo "[VLA_PRUNER][WARN] missing full baseline ${src}/summary.json"
    fi
  done
}

run_prune_group() {
  local prune="$1"
  local tag
  tag="$(awk -v p="${prune}" 'BEGIN { printf "%02d", int(p * 100 + 0.5) }')"
  local server_pids=()
  local client_pids=()
  echo "[VLA_PRUNER] $(date -Is) RUN_PREFIX=${RUN_PREFIX} prune=${prune}"

  for port in "${PORTS[@]}"; do
    kill_port_server "${port}"
  done

  for i in "${!SUITES[@]}"; do
    local suite="${SUITES[$i]}"
    local gpu="${GPU_IDS[$i]}"
    local port="${PORTS[$i]}"
    local run_name="${RUN_PREFIX}_${METHOD}_${suite}_prune${tag}_50x10tasks"
    if [[ -f "${EVAL_ROOT}/${run_name}/summary.json" ]]; then
      echo "[VLA_PRUNER] skip existing ${run_name}"
      continue
    fi
    VERSION="${VERSION}" SUITE="${suite}" METHOD="${METHOD}" PRUNE_RATE="${prune}" GPU_ID="${gpu}" PORT="${port}" \
      SELECTION_POLICY="${SELECTION_POLICY}" \
      TF_TEMPORAL_GAMMA="${TF_TEMPORAL_GAMMA}" \
      TF_SEMANTIC_WEIGHT="${TF_SEMANTIC_WEIGHT}" \
      TF_ACTION_WEIGHT="${TF_ACTION_WEIGHT}" \
      TF_FASTV_K="${TF_FASTV_K}" \
      TF_VLA_PRUNER_LAYER="${TF_VLA_PRUNER_LAYER}" \
      TF_AV_HIST_W="${TF_AV_HIST_W}" \
      TF_LAMBDA_REDUNDANCY="${TF_LAMBDA_REDUNDANCY}" \
      TF_CANDIDATE_RATIO="${TF_CANDIDATE_RATIO}" \
      TF_MIN_VIEW_SHARE="${TF_MIN_VIEW_SHARE}" \
      TF_MAX_VIEW_SHARE="${TF_MAX_VIEW_SHARE}" \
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

{
  echo "[VLA_PRUNER] $(date -Is) start"
  echo "[VLA_PRUNER] EVAL_ROOT=${EVAL_ROOT}"
  echo "[VLA_PRUNER] PIPELINE_DIR=${PIPELINE_DIR}"
  echo "[VLA_PRUNER] GPU_IDS=${GPU_IDS[*]} PORTS=${PORTS[*]}"
  echo "[VLA_PRUNER] PRUNE_RATES=${PRUNE_RATES}"
  echo "[VLA_PRUNER] official_add_oft=true selection_policy=${SELECTION_POLICY} fastv_k=${TF_FASTV_K} vla_pruner_layer=${TF_VLA_PRUNER_LAYER} hist_w=${TF_AV_HIST_W}"
  echo "[VLA_PRUNER] params temporal=${TF_TEMPORAL_GAMMA} semantic=${TF_SEMANTIC_WEIGHT} action=${TF_ACTION_WEIGHT} redundancy=${TF_LAMBDA_REDUNDANCY} candidate=${TF_CANDIDATE_RATIO} view=[${TF_MIN_VIEW_SHARE},${TF_MAX_VIEW_SHARE}]"
} | tee -a "${PIPELINE_DIR}/pipeline.log"

reuse_full_baseline
for prune in ${PRUNE_RATES}; do
  run_prune_group "${prune}" 2>&1 | tee -a "${PIPELINE_DIR}/pipeline.log"
done

python causal_pruning/common/compare_online_results.py \
  --eval_root "${EVAL_ROOT}" \
  --run_prefix "${RUN_PREFIX}" \
  --version_name "${RUN_PREFIX}" \
  --output_csv "${PIPELINE_DIR}/${RUN_PREFIX}_online_detail.csv" \
  --output_aggregate_csv "${PIPELINE_DIR}/${RUN_PREFIX}_online_aggregate.csv" \
  --output_md "${PIPELINE_DIR}/${RUN_PREFIX}_online_comparison.md" \
  > "${PIPELINE_DIR}/logs/${RUN_PREFIX}_compare_online_results.log" 2>&1 || true

echo "[VLA_PRUNER] $(date -Is) done: ${PIPELINE_DIR}/${RUN_PREFIX}_online_comparison.md" | tee -a "${PIPELINE_DIR}/pipeline.log"
