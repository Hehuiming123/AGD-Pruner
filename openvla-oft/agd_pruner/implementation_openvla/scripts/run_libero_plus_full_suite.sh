#!/usr/bin/env bash
set -euo pipefail

# Single-suite LIBERO-Plus runner.  It starts one full OpenVLA-OFT HTTP policy
# server, waits until /metadata is ready, runs the LIBERO-Plus client, and then
# stops the server.  Launch one copy per GPU/suite for robust parallel eval.

cd .

OPENVLA_ENV_PREFIX="${OPENVLA_ENV_PREFIX:-~/miniconda3/envs/openvla-oft}"
PYTHON_BIN="${PYTHON_BIN:-${OPENVLA_ENV_PREFIX}/bin/python}"
SUITE="${SUITE:?SUITE is required}"
GPU_ID="${GPU_ID:?GPU_ID is required}"
PORT="${PORT:?PORT is required}"
OUT_ROOT="${OUT_ROOT:?OUT_ROOT is required}"
CHECKPOINT="${CHECKPOINT:-checkpoints/openvla_oft/libero_all}"
LIBERO_PLUS_ROOT="${LIBERO_PLUS_ROOT:-~/LIBERO-plus}"
LIBERO_PLUS_CONFIG="${LIBERO_PLUS_CONFIG:-./outputs/libero_plus_smoke/config}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-1}"
DTYPE="${DTYPE:-bf16}"
TASK_START="${TASK_START:-}"
TASK_END="${TASK_END:-}"

mkdir -p "${OUT_ROOT}/logs" "${OUT_ROOT}/pids" "${OUT_ROOT}/${SUITE}"
SERVER_LOG="${OUT_ROOT}/logs/${SUITE}_server.log"
EVAL_LOG="${OUT_ROOT}/logs/${SUITE}_eval_driver.log"

echo "[${SUITE}] runner start: gpu=${GPU_ID} port=${PORT} out=${OUT_ROOT} task_start=${TASK_START:-all} task_end=${TASK_END:-all}"

export CONDA_PREFIX="${OPENVLA_ENV_PREFIX}"
export PATH="${OPENVLA_ENV_PREFIX}/bin:${PATH}"
export OPENVLA_DISABLE_LLM_SHARD="${OPENVLA_DISABLE_LLM_SHARD:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
ORIG_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
# Do not expose conda ImageMagick/CUDA libraries to the policy server.  PyTorch
# wheels carry their own CUDA runtime libraries, and a conda libnvJitLink in
# LD_LIBRARY_PATH can break torch import with an undefined symbol error.
unset LD_LIBRARY_PATH

VERSION=v1 \
SUITE="${SUITE}" \
METHOD=full \
PRUNE_RATE=0 \
GPU_ID="${GPU_ID}" \
PORT="${PORT}" \
DTYPE="${DTYPE}" \
PRETRAINED_CHECKPOINT="${CHECKPOINT}" \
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
for i in range(240):
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            print("[${SUITE}] server ready", r.text[:500], flush=True)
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
export LD_LIBRARY_PATH="${OPENVLA_ENV_PREFIX}/lib:${ORIG_LD_LIBRARY_PATH}"

task_args=()
if [[ -n "${TASK_START}" ]]; then
  task_args+=(--task_start "${TASK_START}")
fi
if [[ -n "${TASK_END}" ]]; then
  task_args+=(--task_end "${TASK_END}")
fi

set +e
"${PYTHON_BIN}" causal_pruning/common/eval_libero_http.py \
  --benchmark_family libero_plus \
  --task_suite_name "${SUITE}" \
  --server "http://127.0.0.1:${PORT}" \
  --num_trials_per_task "${NUM_TRIALS_PER_TASK}" \
  --seed 7 \
  --output_dir "${OUT_ROOT}" \
  --run_name "${SUITE}" \
  "${task_args[@]}" \
  > "${EVAL_LOG}" 2>&1
client_status=$?
set -e

echo "[${SUITE}] runner finished client_status=${client_status}"
exit "${client_status}"
