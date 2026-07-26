#!/usr/bin/env bash
set -euo pipefail

# Run LIBERO-Plus online evaluation with the same OpenVLA-OFT 4-in-1 policy
# checkpoint on four GPUs.  This script intentionally runs METHOD=full, so it
# checks the official OpenVLA-OFT policy path before adding any pruning method.

cd .

CONDA_SH="${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}"
ENV_NAME="${ENV_NAME:-openvla-oft}"
LIBERO_PLUS_ROOT="${LIBERO_PLUS_ROOT:-~/LIBERO-plus}"
LIBERO_PLUS_CONFIG="${LIBERO_PLUS_CONFIG:-./outputs/libero_plus_smoke/config}"
CHECKPOINT="${CHECKPOINT:-checkpoints/openvla_oft/libero_all}"
OUT_ROOT="${OUT_ROOT:-./outputs/libero_plus_full_4in1_$(date +%Y%m%d_%H%M%S)}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-1}"
DTYPE="${DTYPE:-bf16}"

mkdir -p "${OUT_ROOT}/logs" "${OUT_ROOT}/pids"

SUITES=(libero_spatial libero_object libero_goal libero_10)
GPUS=(4 5 6 7)
PORTS=(20740 20741 20742 20743)

echo "[launcher] OUT_ROOT=${OUT_ROOT}"
echo "[launcher] CHECKPOINT=${CHECKPOINT}"
echo "[launcher] NUM_TRIALS_PER_TASK=${NUM_TRIALS_PER_TASK}"
echo "[launcher] LIBERO_PLUS_ROOT=${LIBERO_PLUS_ROOT}"
echo "[launcher] LIBERO_PLUS_CONFIG=${LIBERO_PLUS_CONFIG}"

run_suite() {
  local suite="$1"
  local gpu="$2"
  local port="$3"
  local run_dir="${OUT_ROOT}/${suite}"
  local server_log="${OUT_ROOT}/logs/${suite}_server.log"
  local eval_log="${OUT_ROOT}/logs/${suite}_eval_driver.log"
  mkdir -p "${run_dir}"

  echo "[${suite}] start server on GPU ${gpu}, port ${port}"
  (
    source "${CONDA_SH}"
    conda activate "${ENV_NAME}"
    export OPENVLA_DISABLE_LLM_SHARD=1
    export PYTHONUNBUFFERED=1
    VERSION=v1 \
    SUITE="${suite}" \
    METHOD=full \
    PRUNE_RATE=0 \
    GPU_ID="${gpu}" \
    PORT="${port}" \
    DTYPE="${DTYPE}" \
    PRETRAINED_CHECKPOINT="${CHECKPOINT}" \
      bash causal_pruning/scripts/start_pruning_policy_server.sh
  ) > "${server_log}" 2>&1 &
  local server_pid=$!
  echo "${server_pid}" > "${OUT_ROOT}/pids/${suite}_server.pid"

  echo "[${suite}] wait for /metadata"
  python - <<PY
import requests, time, sys
url = "http://127.0.0.1:${port}/metadata"
for i in range(180):
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            print("[${suite}] server ready", r.text[:500], flush=True)
            sys.exit(0)
    except Exception:
        pass
    time.sleep(5)
print("[${suite}] server NOT ready; see ${server_log}", flush=True)
sys.exit(1)
PY

  echo "[${suite}] start LIBERO-Plus eval"
  (
    source "${CONDA_SH}"
    conda activate "${ENV_NAME}"
    export LIBERO_HOME="${LIBERO_PLUS_ROOT}"
    export LIBERO_CONFIG_PATH="${LIBERO_PLUS_CONFIG}"
    export PYTHONPATH="${LIBERO_PLUS_ROOT}:${PYTHONPATH:-}"
    export MUJOCO_GL=osmesa
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
    export PYTHONUNBUFFERED=1
    python causal_pruning/common/eval_libero_http.py \
      --benchmark_family libero_plus \
      --task_suite_name "${suite}" \
      --server "http://127.0.0.1:${port}" \
      --num_trials_per_task "${NUM_TRIALS_PER_TASK}" \
      --seed 7 \
      --output_dir "${OUT_ROOT}" \
      --run_name "${suite}"
  ) > "${eval_log}" 2>&1
  local eval_status=$?

  echo "[${suite}] eval finished with status ${eval_status}; stopping server"
  kill "${server_pid}" >/dev/null 2>&1 || true
  wait "${server_pid}" >/dev/null 2>&1 || true
  exit "${eval_status}"
}

for i in "${!SUITES[@]}"; do
  run_suite "${SUITES[$i]}" "${GPUS[$i]}" "${PORTS[$i]}" &
  echo $! > "${OUT_ROOT}/pids/${SUITES[$i]}_worker.pid"
  sleep 8
done

wait
echo "[launcher] all LIBERO-Plus full-policy workers finished"
