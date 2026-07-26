#!/usr/bin/env bash
set -euo pipefail

# Sequential, single-GPU latency subset benchmark.
#
# This is intended to match the "policy latency / action-chunk latency" used by
# VLA pruning papers more closely than the large parallel LIBERO evaluation:
# one GPU, one server, one client, fixed suite/task subset, sequential methods.
#
# Default protocol:
#   4 suites * 10 tasks * 1 rollout for Full = 40 rollouts
#   4 methods * 4 prune rates * 4 suites * 10 tasks * 1 rollout = 640 rollouts
#   total = 680 rollouts

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

VERSION="${VERSION:-v1}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-19380}"
SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"
TASK_IDS="${TASK_IDS:-0 1 2 3 4 5 6 7 8 9}"
NUM_TRIALS="${NUM_TRIALS:-1}"
PRUNE_RATES="${PRUNE_RATES:-0.1 0.3 0.5 0.7}"
BENCH_METHODS="${BENCH_METHODS:-v1new v11 temporal v12}"
INCLUDE_V13="${INCLUDE_V13:-0}"
GATE_CHECKPOINT="${GATE_CHECKPOINT:-outputs/causal_pruning_v1_gate_rank_retune_sweep/v1_retune_D_multikeep_lr3e5_e12_p256_val8192_h512_w05153050/best.pt}"
VALIDATE_ONLY="${VALIDATE_ONLY:-0}"

WAIT_FOR_GPU_IDLE="${WAIT_FOR_GPU_IDLE:-1}"
GPU_IDLE_MEM_MB="${GPU_IDLE_MEM_MB:-1024}"
GPU_IDLE_POLL_S="${GPU_IDLE_POLL_S:-60}"
SERVER_START_TIMEOUT_S="${SERVER_START_TIMEOUT_S:-900}"

STAMP="${STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
SUITE_TAG="${SUITES// /_}"
RUN_PREFIX="${RUN_PREFIX:-latency_subset_${SUITE_TAG}_task${TASK_IDS// /_}_n${NUM_TRIALS}}"
EVAL_ROOT="${EVAL_ROOT:-outputs/latency_subset_benchmark_${STAMP}/eval}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/latency_subset_benchmark_${STAMP}}"

mkdir -p "${PIPELINE_DIR}/logs" "${EVAL_ROOT}"
exec > >(tee -a "${PIPELINE_DIR}/pipeline.log") 2>&1

echo "[LATENCY] start $(date -Is)"
echo "[LATENCY] GPU_ID=${GPU_ID} PORT=${PORT}"
echo "[LATENCY] SUITES=${SUITES} TASK_IDS=${TASK_IDS} NUM_TRIALS=${NUM_TRIALS}"
echo "[LATENCY] PRUNE_RATES=${PRUNE_RATES}"
if [[ "${INCLUDE_V13}" == "1" ]]; then
  BENCH_METHODS="${BENCH_METHODS} v13s v13m v13g v13all"
fi
echo "[LATENCY] BENCH_METHODS=${BENCH_METHODS}"
echo "[LATENCY] EVAL_ROOT=${EVAL_ROOT}"
echo "[LATENCY] RUN_PREFIX=${RUN_PREFIX}"
echo "[LATENCY] GATE_CHECKPOINT=${GATE_CHECKPOINT}"
echo "[LATENCY] rollout count = full(${SUITES}) * tasks(${TASK_IDS}) * n(${NUM_TRIALS}) + methods(${BENCH_METHODS}) * prune_rates(${PRUNE_RATES}) * suites * tasks * n"
echo "[LATENCY] VALIDATE_ONLY=${VALIDATE_ONLY}"

if [[ ! -f "${GATE_CHECKPOINT}" ]]; then
  echo "[LATENCY][ERROR] missing GATE_CHECKPOINT=${GATE_CHECKPOINT}" >&2
  exit 2
fi

if [[ "${VALIDATE_ONLY}" == "1" ]]; then
  echo "[LATENCY][VALIDATE] checking helper scripts and imports without starting server/client"
  bash -n causal_pruning/scripts/start_pruning_policy_server.sh
  bash -n causal_pruning/scripts/run_libero_http_eval.sh
  python -m py_compile causal_pruning/common/summarize_latency_subset.py
  python - <<PY
from pathlib import Path
root = Path("${ROOT}")
print("[LATENCY][VALIDATE] root exists:", root.exists())
print("[LATENCY][VALIDATE] checkpoint exists:", Path("${GATE_CHECKPOINT}").exists())
print("[LATENCY][VALIDATE] planned suites:", "${SUITES}".split())
print("[LATENCY][VALIDATE] planned methods:", "${BENCH_METHODS}".split())
print("[LATENCY][VALIDATE] planned prune rates:", "${PRUNE_RATES}".split())
print("[LATENCY][VALIDATE] planned task ids:", "${TASK_IDS}".split())
PY
  echo "[LATENCY][VALIDATE] ok"
  exit 0
fi

gpu_mem_used() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU_ID}" | head -1 | tr -d ' '
}

wait_gpu_idle() {
  if [[ "${WAIT_FOR_GPU_IDLE}" != "1" ]]; then
    return 0
  fi
  echo "[LATENCY] waiting for GPU ${GPU_ID} memory <= ${GPU_IDLE_MEM_MB} MiB"
  while true; do
    local used
    used="$(gpu_mem_used || echo 999999)"
    if [[ "${used}" =~ ^[0-9]+$ ]] && (( used <= GPU_IDLE_MEM_MB )); then
      echo "[LATENCY] GPU ${GPU_ID} idle enough: ${used} MiB"
      return 0
    fi
    echo "[LATENCY] GPU ${GPU_ID} busy: ${used} MiB; sleep ${GPU_IDLE_POLL_S}s"
    sleep "${GPU_IDLE_POLL_S}"
  done
}

kill_port_server() {
  local port="$1"
  local pids
  pids="$(pgrep -f "server_pruning_policy.py.*--port ${port}|server_fastv_pruning_policy.py.*--port ${port}" || true)"
  if [[ -n "${pids}" ]]; then
    echo "[LATENCY] killing stale server(s) on port ${port}: ${pids}"
    kill ${pids} >/dev/null 2>&1 || true
    sleep 5
    pids="$(pgrep -f "server_pruning_policy.py.*--port ${port}|server_fastv_pruning_policy.py.*--port ${port}" || true)"
    if [[ -n "${pids}" ]]; then
      echo "[LATENCY] force killing stale server(s) on port ${port}: ${pids}"
      kill -9 ${pids} >/dev/null 2>&1 || true
      sleep 2
    fi
  fi
}

wait_server() {
  local port="$1"
  local start
  start="$(date +%s)"
  while true; do
    if python - <<PY >/dev/null 2>&1
import requests
requests.get("http://127.0.0.1:${port}/metadata", timeout=5).raise_for_status()
PY
    then
      return 0
    fi
    if (( $(date +%s) - start > SERVER_START_TIMEOUT_S )); then
      echo "[LATENCY][ERROR] timeout waiting for port ${port}" >&2
      return 1
    fi
    sleep 5
  done
}

cleanup() {
  kill_port_server "${PORT}" || true
}
trap cleanup EXIT

run_setting() {
  local suite="$1"
  shift
  local method_key="$1"
  local display="$2"
  local method="$3"
  local prune="$4"
  local selection_policy="$5"
  local spatial_alpha="$6"
  local local_window="$7"
  local seed_ratio="$8"
  local ema_beta="$9"
  local persist_ratio="${10}"
  local enable_spatial="${11}"
  local enable_temporal="${12}"
  local enable_semantic="${13}"
  local enable_motion="${14}"
  local enable_geometric="${15}"
  local semantic_ratio="${16}"
  local motion_ratio="${17}"
  local geometric_ratio="${18}"
  local causal_seed_ratio="${19}"

  local tag
  if [[ "${method_key}" == "full" ]]; then
    tag="full"
  else
    tag="$(python - <<PY
prune = float("${prune}")
print(f"prune{int(round(prune * 100)):02d}")
PY
)"
  fi
  local run_name
  if [[ "${method_key}" == "full" ]]; then
    run_name="${RUN_PREFIX}_full_${suite}"
  else
    run_name="${RUN_PREFIX}_${method_key}_${suite}_${tag}"
  fi
  if [[ -f "${EVAL_ROOT}/${run_name}/summary.json" ]]; then
    echo "[LATENCY] skip existing ${run_name}"
    return 0
  fi

  echo "[LATENCY] run ${display} method=${method} prune=${prune} policy=${selection_policy} run=${run_name} start=$(date -Is)"
  kill_port_server "${PORT}"

  if [[ "${method}" == "fastv" ]]; then
    VERSION="${VERSION}" SUITE="${suite}" METHOD="fastv" PRUNE_RATE="${prune}" GPU_ID="${GPU_ID}" PORT="${PORT}" \
      FASTV_K="${FASTV_K:-3}" FASTV_QUERY_MODE="${FASTV_QUERY_MODE:-last_token}" GLOBAL_TOPK="${FASTV_GLOBAL_TOPK:-1}" \
      bash causal_pruning/scripts/start_fastv_pruning_policy_server.sh \
      > "${PIPELINE_DIR}/logs/${run_name}_server.log" 2>&1 &
  else
    VERSION="${VERSION}" SUITE="${suite}" METHOD="${method}" PRUNE_RATE="${prune}" GPU_ID="${GPU_ID}" PORT="${PORT}" \
      GATE_CHECKPOINT="${GATE_CHECKPOINT}" SELECTION_POLICY="${selection_policy}" \
      SPATIAL_ALPHA="${spatial_alpha}" LOCAL_WINDOW="${local_window}" SEED_RATIO="${seed_ratio}" \
      EMA_BETA="${ema_beta}" PERSIST_RATIO="${persist_ratio}" \
      ENABLE_SPATIAL="${enable_spatial}" ENABLE_TEMPORAL="${enable_temporal}" \
      ENABLE_SEMANTIC_ANCHOR="${enable_semantic}" ENABLE_MOTION_ANCHOR="${enable_motion}" \
      ENABLE_GEOMETRIC_ANCHOR="${enable_geometric}" SEMANTIC_ANCHOR_RATIO="${semantic_ratio}" \
      MOTION_ANCHOR_RATIO="${motion_ratio}" GEOMETRIC_ANCHOR_RATIO="${geometric_ratio}" \
      VIEW_MIN_BUDGET_SHARE="${VIEW_MIN_BUDGET_SHARE:-0.35}" VIEW_MAX_BUDGET_SHARE="${VIEW_MAX_BUDGET_SHARE:-0.65}" \
      ENABLE_REDUNDANCY="${ENABLE_REDUNDANCY:-0}" ENABLE_VIEW_COMPLEMENT="${ENABLE_VIEW_COMPLEMENT:-0}" \
      ENABLE_CAUSAL_MEMORY="${ENABLE_CAUSAL_MEMORY:-0}" CANDIDATE_RATIO="${CANDIDATE_RATIO:-2.0}" \
      LAMBDA_REDUNDANCY="${LAMBDA_REDUNDANCY:-0.10}" LAMBDA_VIEW="${LAMBDA_VIEW:-0.05}" \
      LAMBDA_MEMORY="${LAMBDA_MEMORY:-0.10}" MEMORY_DECAY="${MEMORY_DECAY:-0.80}" \
      MEMORY_NEIGHBOR_RADIUS="${MEMORY_NEIGHBOR_RADIUS:-0.08}" MIN_TOKENS_PER_VIEW="${MIN_TOKENS_PER_VIEW:--1}" \
      MIN_VIEW_BUDGET_SHARE="${MIN_VIEW_BUDGET_SHARE:-0.20}" \
      CAUSAL_SEED_RATIO="${causal_seed_ratio}" \
      bash causal_pruning/scripts/start_pruning_policy_server.sh \
      > "${PIPELINE_DIR}/logs/${run_name}_server.log" 2>&1 &
  fi
  local server_pid="$!"

  wait_server "${PORT}"
  python - <<PY
import json, requests
meta = requests.get("http://127.0.0.1:${PORT}/metadata", timeout=30).json()
print("[LATENCY] server metadata:", json.dumps(meta, ensure_ascii=False))
PY

  VERSION="${VERSION}" SUITE="${suite}" SERVER="http://127.0.0.1:${PORT}" NUM_TRIALS="${NUM_TRIALS}" \
    TASK_IDS="${TASK_IDS}" OUTPUT_DIR="${EVAL_ROOT}" RUN_NAME="${run_name}" \
    bash causal_pruning/scripts/run_libero_http_eval.sh \
    > "${PIPELINE_DIR}/logs/${run_name}_client.log" 2>&1

  kill "${server_pid}" >/dev/null 2>&1 || true
  wait "${server_pid}" >/dev/null 2>&1 || true
  kill_port_server "${PORT}"
  echo "[LATENCY] done ${run_name} $(date -Is)"
}

run_method_for_suite() {
  local suite="$1"
  local method_key="$2"
  local prune="$3"

  case "${method_key}" in
    v1new)
      run_setting "${suite}" "v1new" "V1-new Gate" "gate" "${prune}" "topk" "1.0" "1" "1.0" "0.7" "0.1" "0" "0" "0" "0" "0" "0.0" "0.0" "0.0" "-1.0"
      ;;
    fastv)
      run_setting "${suite}" "fastv" "FastV" "fastv" "${prune}" "global_topk" "1.0" "1" "1.0" "0.7" "0.1" "0" "0" "0" "0" "0" "0.0" "0.0" "0.0" "-1.0"
      ;;
    v11)
      run_setting "${suite}" "v11" "V1.1 Spatial" "gate" "${prune}" "spatial_v11" "0.8" "3" "0.7" "0.7" "0.1" "0" "0" "0" "0" "0" "0.0" "0.0" "0.0" "-1.0"
      ;;
    temporal)
      run_setting "${suite}" "temporal" "Temporal-only" "gate" "${prune}" "temporal_only" "1.0" "1" "1.0" "0.7" "0.1" "0" "0" "0" "0" "0" "0.0" "0.0" "0.0" "-1.0"
      ;;
    v12)
      run_setting "${suite}" "v12" "V1.2 Spatial+Temporal" "gate" "${prune}" "temporal_v12" "0.8" "3" "0.7" "0.7" "0.1" "0" "0" "0" "0" "0" "0.0" "0.0" "0.0" "-1.0"
      ;;
    v14global)
      run_setting "${suite}" "v14global" "V1.4-A Global-Causal" "gate" "${prune}" "global_topk" "1.0" "1" "1.0" "0.7" "0.1" "0" "0" "0" "0" "0" "0.0" "0.0" "0.0" "-1.0"
      ;;
    v14adaptive)
      VIEW_MIN_BUDGET_SHARE="${VIEW_MIN_BUDGET_SHARE:-0.35}" VIEW_MAX_BUDGET_SHARE="${VIEW_MAX_BUDGET_SHARE:-0.65}" \
      run_setting "${suite}" "v14adaptive" "V1.4-B View-Adaptive" "gate" "${prune}" "view_adaptive" "1.0" "1" "1.0" "0.7" "0.1" "0" "0" "0" "0" "0" "0.0" "0.0" "0.0" "-1.0"
      ;;
    comp_mmr)
      ENABLE_REDUNDANCY=1 ENABLE_VIEW_COMPLEMENT=0 ENABLE_CAUSAL_MEMORY=0 \
      CANDIDATE_RATIO="${CANDIDATE_RATIO:-2.0}" LAMBDA_REDUNDANCY="${LAMBDA_REDUNDANCY:-0.10}" \
      run_setting "${suite}" "comp_mmr" "Causal+MMR" "gate" "${prune}" "complementary" "1.0" "1" "1.0" "0.7" "0.1" "0" "0" "0" "0" "0" "0.0" "0.0" "0.0" "-1.0"
      ;;
    comp_view)
      ENABLE_REDUNDANCY=0 ENABLE_VIEW_COMPLEMENT=1 ENABLE_CAUSAL_MEMORY=0 \
      LAMBDA_VIEW="${LAMBDA_VIEW:-0.05}" MIN_TOKENS_PER_VIEW="${MIN_TOKENS_PER_VIEW:--1}" MIN_VIEW_BUDGET_SHARE="${MIN_VIEW_BUDGET_SHARE:-0.20}" \
      run_setting "${suite}" "comp_view" "Causal+ViewBudget" "gate" "${prune}" "complementary" "1.0" "1" "1.0" "0.7" "0.1" "0" "0" "0" "0" "0" "0.0" "0.0" "0.0" "-1.0"
      ;;
    comp_mmr_view)
      ENABLE_REDUNDANCY=1 ENABLE_VIEW_COMPLEMENT=1 ENABLE_CAUSAL_MEMORY=0 \
      CANDIDATE_RATIO="${CANDIDATE_RATIO:-2.0}" LAMBDA_REDUNDANCY="${LAMBDA_REDUNDANCY:-0.10}" \
      LAMBDA_VIEW="${LAMBDA_VIEW:-0.05}" MIN_TOKENS_PER_VIEW="${MIN_TOKENS_PER_VIEW:--1}" MIN_VIEW_BUDGET_SHARE="${MIN_VIEW_BUDGET_SHARE:-0.20}" \
      run_setting "${suite}" "comp_mmr_view" "Causal+MMR+View" "gate" "${prune}" "complementary" "1.0" "1" "1.0" "0.7" "0.1" "0" "0" "0" "0" "0" "0.0" "0.0" "0.0" "-1.0"
      ;;
    comp_full)
      ENABLE_REDUNDANCY=1 ENABLE_VIEW_COMPLEMENT=1 ENABLE_CAUSAL_MEMORY=1 \
      CANDIDATE_RATIO="${CANDIDATE_RATIO:-2.0}" LAMBDA_REDUNDANCY="${LAMBDA_REDUNDANCY:-0.10}" \
      LAMBDA_VIEW="${LAMBDA_VIEW:-0.05}" LAMBDA_MEMORY="${LAMBDA_MEMORY:-0.10}" MEMORY_DECAY="${MEMORY_DECAY:-0.80}" \
      MEMORY_NEIGHBOR_RADIUS="${MEMORY_NEIGHBOR_RADIUS:-0.08}" MIN_TOKENS_PER_VIEW="${MIN_TOKENS_PER_VIEW:--1}" MIN_VIEW_BUDGET_SHARE="${MIN_VIEW_BUDGET_SHARE:-0.20}" \
      run_setting "${suite}" "comp_full" "Causal+MMR+View+Memory" "gate" "${prune}" "complementary" "1.0" "1" "1.0" "0.7" "0.1" "0" "0" "0" "0" "0" "0.0" "0.0" "0.0" "-1.0"
      ;;
    v13s)
      run_setting "${suite}" "v13s" "V1.3-S Semantic" "gate" "${prune}" "switch" "0.8" "3" "0.7" "0.7" "0.1" "1" "1" "1" "0" "0" "0.10" "0.0" "0.0" "0.90"
      ;;
    v13m)
      run_setting "${suite}" "v13m" "V1.3-M Motion" "gate" "${prune}" "switch" "0.8" "3" "0.7" "0.7" "0.1" "1" "1" "0" "1" "0" "0.0" "0.10" "0.0" "0.90"
      ;;
    v13g)
      run_setting "${suite}" "v13g" "V1.3-G Geometric" "gate" "${prune}" "switch" "0.8" "3" "0.7" "0.7" "0.1" "1" "1" "0" "0" "1" "0.0" "0.0" "0.05" "0.95"
      ;;
    v13all)
      run_setting "${suite}" "v13all" "V1.3-All Anchors" "gate" "${prune}" "switch" "0.8" "3" "0.7" "0.7" "0.1" "1" "1" "1" "1" "1" "0.08" "0.08" "0.04" "0.80"
      ;;
    *)
      echo "[LATENCY][ERROR] unknown BENCH_METHOD=${method_key}" >&2
      exit 2
      ;;
  esac
}

wait_gpu_idle

# Full baseline is measured on exactly the same task subset for every suite.
for suite in ${SUITES}; do
  run_setting "${suite}" "full" "Full" "full" "0.0" "topk" "1.0" "1" "1.0" "0.7" "0.1" "0" "0" "0" "0" "0" "0.0" "0.0" "0.0" "-1.0"
done

for prune in ${PRUNE_RATES}; do
  for suite in ${SUITES}; do
    for method_key in ${BENCH_METHODS}; do
      run_method_for_suite "${suite}" "${method_key}" "${prune}"
    done
  done
done

python causal_pruning/common/summarize_latency_subset.py \
  --eval_root "${EVAL_ROOT}" \
  --run_prefix "${RUN_PREFIX}" \
  --suites ${SUITES} \
  --methods ${BENCH_METHODS} \
  --prune_rates ${PRUNE_RATES} \
  --output_csv "${PIPELINE_DIR}/latency_subset_summary.csv" \
  --output_md "${PIPELINE_DIR}/latency_subset_summary.md"

echo "[LATENCY] summary: ${PIPELINE_DIR}/latency_subset_summary.md"
echo "[LATENCY] done $(date -Is)"
