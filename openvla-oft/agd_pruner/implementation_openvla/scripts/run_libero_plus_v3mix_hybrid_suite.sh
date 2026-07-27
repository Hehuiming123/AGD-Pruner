#!/usr/bin/env bash
set -euo pipefail

# Single-suite LIBERO-Plus runner for our best prune70 action-gradient selector.
#
# It starts one HTTP policy server with:
#   V3 mixed-label Gate + evidence-soft safeguard + hybrid tail repair
# and evaluates it with the LIBERO-Plus client.  This mirrors
# run_libero_plus_full_suite.sh, but uses METHOD=gate and the same selector
# configuration that produced the best LIBERO prune70 result.
#
# This script is inert by itself; launch it via
# launch_libero_plus_v3mix_hybrid_prune70_4gpu_safe.sh.

cd .

OPENVLA_ENV_PREFIX="${OPENVLA_ENV_PREFIX:-~/miniconda3/envs/openvla-oft}"
PYTHON_BIN="${PYTHON_BIN:-${OPENVLA_ENV_PREFIX}/bin/python}"
SUITE="${SUITE:?SUITE is required}"
GPU_ID="${GPU_ID:?GPU_ID is required}"
PORT="${PORT:?PORT is required}"
OUT_ROOT="${OUT_ROOT:?OUT_ROOT is required}"
CHECKPOINT="${CHECKPOINT:-checkpoints/openvla_oft/libero_all}"
GATE_CHECKPOINT="${GATE_CHECKPOINT:-outputs/causal_pruning_v3mix_pure20_conservative_evidence/gate_sweep/v3mix_pure20_B_allrank_lr5e5_p1024/best.pt}"
LIBERO_PLUS_ROOT="${LIBERO_PLUS_ROOT:-~/LIBERO-plus}"
LIBERO_PLUS_CONFIG="${LIBERO_PLUS_CONFIG:-./outputs/libero_plus_smoke/config}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-1}"
PRUNE_RATE="${PRUNE_RATE:-0.7}"
DTYPE="${DTYPE:-bf16}"
TASK_START="${TASK_START:-}"
TASK_END="${TASK_END:-}"
MAX_STEPS="${MAX_STEPS:-}"

mkdir -p "${OUT_ROOT}/logs" "${OUT_ROOT}/pids" "${OUT_ROOT}/${SUITE}"
SERVER_LOG="${SERVER_LOG:-${OUT_ROOT}/logs/${SUITE}_server.log}"
EVAL_LOG="${EVAL_LOG:-${OUT_ROOT}/logs/${SUITE}_eval_driver.log}"
RUN_NAME="${RUN_NAME:-${SUITE}}"

echo "[${SUITE}] V3mix hybrid runner start: gpu=${GPU_ID} port=${PORT} prune=${PRUNE_RATE} out=${OUT_ROOT}"
echo "[${SUITE}] checkpoint=${CHECKPOINT}"
echo "[${SUITE}] gate=${GATE_CHECKPOINT}"

export CONDA_PREFIX="${OPENVLA_ENV_PREFIX}"
export PATH="${OPENVLA_ENV_PREFIX}/bin:${PATH}"
export OPENVLA_DISABLE_LLM_SHARD="${OPENVLA_DISABLE_LLM_SHARD:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
ORIG_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
unset LD_LIBRARY_PATH

VERSION=v1 \
SUITE="${SUITE}" \
METHOD=gate \
SELECTION_POLICY=guarded \
PRUNE_RATE="${PRUNE_RATE}" \
GPU_ID="${GPU_ID}" \
PORT="${PORT}" \
DTYPE="${DTYPE}" \
PRETRAINED_CHECKPOINT="${CHECKPOINT}" \
GATE_CHECKPOINT="${GATE_CHECKPOINT}" \
ENABLE_VIEW_COMPLEMENT=1 \
ENABLE_REDUNDANCY=1 \
ENABLE_SEMANTIC_ANCHOR=1 \
VIEW_MIN_BUDGET_SHARE="${VIEW_MIN_BUDGET_SHARE:-0.40}" \
VIEW_MAX_BUDGET_SHARE="${VIEW_MAX_BUDGET_SHARE:-0.60}" \
GUARDED_BASE_BUDGET_POLICY="${GUARDED_BASE_BUDGET_POLICY:-per_camera}" \
RISK_MODE="${RISK_MODE:-evidence_soft}" \
RISK_ACTIVE_THRESHOLD="${RISK_ACTIVE_THRESHOLD:-0.0}" \
RISK_SCALE_BY_PRUNE="${RISK_SCALE_BY_PRUNE:-1}" \
RISK_PRUNE_REFERENCE="${RISK_PRUNE_REFERENCE:-0.70}" \
RISK_PRUNE_POWER="${RISK_PRUNE_POWER:-2.0}" \
RISK_MODULE_ACTIVE_THRESHOLD="${RISK_MODULE_ACTIVE_THRESHOLD:-0.20}" \
RISK_BIAS="${RISK_BIAS:--0.8}" \
RISK_TEMPERATURE="${RISK_TEMPERATURE:-4.0}" \
RISK_WEIGHT_CONCENTRATION="${RISK_WEIGHT_CONCENTRATION:-1.0}" \
RISK_WEIGHT_VIEW="${RISK_WEIGHT_VIEW:-1.0}" \
RISK_WEIGHT_SEMANTIC="${RISK_WEIGHT_SEMANTIC:-1.0}" \
RISK_WEIGHT_UNCERTAINTY="${RISK_WEIGHT_UNCERTAINTY:-0.5}" \
RISK_WEIGHT_SIMILARITY="${RISK_WEIGHT_SIMILARITY:-0.5}" \
CONDITIONAL_SPATIAL_THRESHOLD="${CONDITIONAL_SPATIAL_THRESHOLD:-0.25}" \
CONDITIONAL_VIEW_LOW="${CONDITIONAL_VIEW_LOW:-0.35}" \
CONDITIONAL_VIEW_HIGH="${CONDITIONAL_VIEW_HIGH:-0.65}" \
CONDITIONAL_MIN_PRUNE_FOR_SAFEGUARD="${CONDITIONAL_MIN_PRUNE_FOR_SAFEGUARD:-0.50}" \
CONDITIONAL_MIN_PRUNE_FOR_SEMANTIC="${CONDITIONAL_MIN_PRUNE_FOR_SEMANTIC:-0.50}" \
SEMANTIC_ANCHOR_RATIO="${SEMANTIC_ANCHOR_RATIO:-0.05}" \
SEMANTIC_IOU_THRESHOLD="${SEMANTIC_IOU_THRESHOLD:-0.25}" \
LAMBDA_REDUNDANCY="${LAMBDA_REDUNDANCY:-0.04}" \
CANDIDATE_RATIO="${CANDIDATE_RATIO:-1.5}" \
REDUNDANCY_MODE="${REDUNDANCY_MODE:-spatial_nms}" \
HYBRID_TAIL_REPAIR="${HYBRID_TAIL_REPAIR:-1}" \
HYBRID_TAIL_SEED_RATIO_LOW="${HYBRID_TAIL_SEED_RATIO_LOW:-0.98}" \
HYBRID_TAIL_SEED_RATIO_HIGH="${HYBRID_TAIL_SEED_RATIO_HIGH:-0.82}" \
HYBRID_TAIL_MAX_REPLACE_LOW="${HYBRID_TAIL_MAX_REPLACE_LOW:-0.01}" \
HYBRID_TAIL_MAX_REPLACE_HIGH="${HYBRID_TAIL_MAX_REPLACE_HIGH:-0.10}" \
  bash causal_pruning/scripts/start_pruning_policy_server.sh \
  > "${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
echo "${SERVER_PID}" > "${OUT_ROOT}/pids/${SUITE}_server.pid"

cleanup() {
  kill "${SERVER_PID}" >/dev/null 2>&1 || true
  wait "${SERVER_PID}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

"${PYTHON_BIN}" - <<PY
import requests, time, sys
url = "http://127.0.0.1:${PORT}/metadata"
for _ in range(240):
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            meta = r.json()
            print("[${SUITE}] server ready", meta, flush=True)
            if meta.get("method") != "gate" or abs(float(meta.get("prune_rate", -1)) - float("${PRUNE_RATE}")) > 1e-6:
                print("[${SUITE}] metadata mismatch", meta, flush=True)
                sys.exit(2)
            sys.exit(0)
    except Exception:
        pass
    time.sleep(5)
print("[${SUITE}] server NOT ready; see ${SERVER_LOG}", flush=True)
sys.exit(1)
PY

export LIBERO_HOME="${LIBERO_PLUS_ROOT}"
export LIBERO_CONFIG_PATH="${LIBERO_PLUS_CONFIG}"
export PYTHONPATH="${LIBERO_PLUS_ROOT}:${PYTHONPATH:-}"
export MUJOCO_GL=osmesa
# Prefer the CUDA libraries bundled with this PyTorch environment. Otherwise a
# system libnvJitLink can be picked ahead of torch's CUDA 12.1 cusparse build.
TORCH_NVIDIA_ROOT="${OPENVLA_ENV_PREFIX}/lib/python3.10/site-packages/nvidia"
TORCH_NVIDIA_LIBS=""
for libdir in "${TORCH_NVIDIA_ROOT}"/*/lib; do
  [ -d "${libdir}" ] || continue
  TORCH_NVIDIA_LIBS="${TORCH_NVIDIA_LIBS:+${TORCH_NVIDIA_LIBS}:}${libdir}"
done
export LD_LIBRARY_PATH="${TORCH_NVIDIA_LIBS}:${OPENVLA_ENV_PREFIX}/lib:${ORIG_LD_LIBRARY_PATH}"

task_args=()
if [[ -n "${TASK_START}" ]]; then
  task_args+=(--task_start "${TASK_START}")
fi
if [[ -n "${TASK_END}" ]]; then
  task_args+=(--task_end "${TASK_END}")
fi
if [[ -n "${MAX_STEPS}" ]]; then
  task_args+=(--max_steps "${MAX_STEPS}")
fi

set +e
"${PYTHON_BIN}" causal_pruning/common/eval_libero_http.py \
  --benchmark_family libero_plus \
  --task_suite_name "${SUITE}" \
  --server "http://127.0.0.1:${PORT}" \
  --num_trials_per_task "${NUM_TRIALS_PER_TASK}" \
  --seed 7 \
  --output_dir "${OUT_ROOT}" \
  --run_name "${RUN_NAME}" \
  "${task_args[@]}" \
  > "${EVAL_LOG}" 2>&1
client_status=$?
set -e

echo "[${SUITE}] V3mix hybrid runner finished client_status=${client_status}"
exit "${client_status}"
