#!/usr/bin/env bash
set -euo pipefail

# VLA-IAP style training-free online evaluation on 4 GPUs.
#
# This script reuses the same OpenVLA-OFT HTTP server/client evaluation
# protocol as our Gate experiments, but switches the selector to
# METHOD=vla_iap / SELECTION_POLICY=vla_iap.  It performs real visual-token
# deletion before the LLM and keeps a fixed token budget for each prune rate.
#
# 中文说明：
# 这是 VLA-IAP 复现版的 LIBERO 在线评测脚本。它不加载 Gate 权重、不训练，
# 只使用 semantic / motion / geometric priors 和 IoU dynamic strategy 做
# training-free token selection。默认按 90/70/50/30 剪枝率顺序评测。

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

VERSION="${VERSION:-v1}"
METHOD="${METHOD:-vla_iap}"
SELECTION_POLICY="${SELECTION_POLICY:-vla_iap}"
EVAL_ROOT="${EVAL_ROOT:-outputs/vla_iap_openvla_oft_online_eval}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/vla_iap_openvla_oft_online_eval_pipeline}"
RUN_PREFIX="${RUN_PREFIX:-openvla_oft_vla_iap}"
FULL_BASELINE_ROOT="${FULL_BASELINE_ROOT:-eval_outputs}"
NUM_TRIALS="${NUM_TRIALS:-50}"
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5 0.3}"
SUITES=(libero_spatial libero_object libero_goal libero_10)
GPU_IDS=(${GPU_IDS:-0 1 2 3})
PORTS=(${PORTS:-20940 20941 20942 20943})

# VLA-IAP paper-style priors.  These are deliberately explicit here so that
# later logs record the exact reproduction setting.
IAP_SEMANTIC_TOP_RATIO="${IAP_SEMANTIC_TOP_RATIO:-0.35}"
IAP_MOTION_TOP_RATIO="${IAP_MOTION_TOP_RATIO:-0.35}"
IAP_GEOMETRIC_TOP_RATIO="${IAP_GEOMETRIC_TOP_RATIO:-0.20}"
IAP_IOU_THRESHOLD="${IAP_IOU_THRESHOLD:-0.20}"
IAP_MOTION_DECAY="${IAP_MOTION_DECAY:-0.80}"
IAP_MIN_VIEW_SHARE="${IAP_MIN_VIEW_SHARE:-0.15}"
IAP_MAX_VIEW_SHARE="${IAP_MAX_VIEW_SHARE:-0.85}"

mkdir -p "${EVAL_ROOT}" "${PIPELINE_DIR}/logs"
echo $$ > "${PIPELINE_DIR}/pipeline.pid"

if [[ "${#GPU_IDS[@]}" -ne 4 || "${#PORTS[@]}" -ne 4 ]]; then
  echo "[VLA_IAP][ERROR] GPU_IDS and PORTS must each contain 4 entries." >&2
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
      echo "[VLA_IAP][ERROR] timeout waiting for server port ${port}" >&2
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
print(f"[VLA_IAP] verified port ${port}: {meta.get('method')} prune={meta.get('prune_rate')}")
PY
}

kill_port_server() {
  local port="$1"
  local pids
  pids="$(pgrep -f "server_pruning_policy.py.*--port ${port}" || true)"
  if [[ -n "${pids}" ]]; then
    echo "[VLA_IAP] killing stale server(s) on port ${port}: ${pids}"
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
  "note": "Reused existing OpenVLA-OFT full baseline for VLA-IAP eval."
}, indent=2) + "\n")
PY
    else
      echo "[VLA_IAP][WARN] missing full baseline ${src}/summary.json"
    fi
  done
}

run_prune_group() {
  local prune="$1"
  local tag
  tag="$(awk -v p="${prune}" 'BEGIN { printf "%02d", int(p * 100 + 0.5) }')"
  local server_pids=()
  local client_pids=()
  echo "[VLA_IAP] $(date -Is) RUN_PREFIX=${RUN_PREFIX} prune=${prune}"

  for port in "${PORTS[@]}"; do
    kill_port_server "${port}"
  done

  for i in "${!SUITES[@]}"; do
    local suite="${SUITES[$i]}"
    local gpu="${GPU_IDS[$i]}"
    local port="${PORTS[$i]}"
    local run_name="${RUN_PREFIX}_${METHOD}_${suite}_prune${tag}_50x10tasks"
    if [[ -f "${EVAL_ROOT}/${run_name}/summary.json" ]]; then
      echo "[VLA_IAP] skip existing ${run_name}"
      continue
    fi
    VERSION="${VERSION}" SUITE="${suite}" METHOD="${METHOD}" PRUNE_RATE="${prune}" GPU_ID="${gpu}" PORT="${port}" \
      SELECTION_POLICY="${SELECTION_POLICY}" \
      IAP_SEMANTIC_TOP_RATIO="${IAP_SEMANTIC_TOP_RATIO}" \
      IAP_MOTION_TOP_RATIO="${IAP_MOTION_TOP_RATIO}" \
      IAP_GEOMETRIC_TOP_RATIO="${IAP_GEOMETRIC_TOP_RATIO}" \
      IAP_IOU_THRESHOLD="${IAP_IOU_THRESHOLD}" \
      IAP_MOTION_DECAY="${IAP_MOTION_DECAY}" \
      IAP_MIN_VIEW_SHARE="${IAP_MIN_VIEW_SHARE}" \
      IAP_MAX_VIEW_SHARE="${IAP_MAX_VIEW_SHARE}" \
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
  echo "[VLA_IAP] $(date -Is) start"
  echo "[VLA_IAP] EVAL_ROOT=${EVAL_ROOT}"
  echo "[VLA_IAP] PIPELINE_DIR=${PIPELINE_DIR}"
  echo "[VLA_IAP] GPU_IDS=${GPU_IDS[*]} PORTS=${PORTS[*]}"
  echo "[VLA_IAP] PRUNE_RATES=${PRUNE_RATES}"
  echo "[VLA_IAP] IAP semantic=${IAP_SEMANTIC_TOP_RATIO} motion=${IAP_MOTION_TOP_RATIO} geometry=${IAP_GEOMETRIC_TOP_RATIO} iou=${IAP_IOU_THRESHOLD} view=[${IAP_MIN_VIEW_SHARE},${IAP_MAX_VIEW_SHARE}]"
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

echo "[VLA_IAP] $(date -Is) done: ${PIPELINE_DIR}/${RUN_PREFIX}_online_comparison.md" | tee -a "${PIPELINE_DIR}/pipeline.log"
