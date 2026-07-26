#!/usr/bin/env bash
set -euo pipefail

cd .

# Safe 4-GPU LIBERO-Plus full-policy launcher.
# It refuses to start unless GPU 4/5/6/7 are all essentially idle, so we do not
# accidentally collide with another user's job or an existing long-running run.

CHECKPOINT="${CHECKPOINT:-checkpoints/openvla_oft/libero_all}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-1}"
OUT_ROOT="${OUT_ROOT:-./outputs/libero_plus_full_4in1_$(date +%Y%m%d_%H%M%S)}"
ALLOW_BUSY="${ALLOW_BUSY:-0}"
MAX_BUSY_MIB="${MAX_BUSY_MIB:-200}"

suites=(libero_spatial libero_object libero_goal libero_10)
gpus=(4 5 6 7)
ports=(20940 20941 20942 20943)

if [[ "${ALLOW_BUSY}" != "1" ]]; then
  for gpu in "${gpus[@]}"; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${gpu}" | tr -d ' ')
    if (( used > MAX_BUSY_MIB )); then
      echo "[safe-launch] GPU ${gpu} is busy (${used} MiB > ${MAX_BUSY_MIB} MiB). Refusing to start." >&2
      echo "[safe-launch] Set ALLOW_BUSY=1 only if you intentionally want to override this guard." >&2
      exit 3
    fi
  done
fi

mkdir -p "${OUT_ROOT}/logs" "${OUT_ROOT}/pids"
echo "${OUT_ROOT}" > outputs/libero_plus_full_4in1_latest_dir.txt

echo "[safe-launch] output: ${OUT_ROOT}"
echo "[safe-launch] checkpoint: ${CHECKPOINT}"
echo "[safe-launch] trials/task: ${NUM_TRIALS_PER_TASK}"

for i in "${!suites[@]}"; do
  suite=${suites[$i]}
  gpu=${gpus[$i]}
  port=${ports[$i]}
  nohup env -u CONDA_PREFIX -u LD_LIBRARY_PATH \
    SUITE="${suite}" \
    GPU_ID="${gpu}" \
    PORT="${port}" \
    OUT_ROOT="${OUT_ROOT}" \
    NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK}" \
    CHECKPOINT="${CHECKPOINT}" \
    bash causal_pruning/scripts/run_libero_plus_full_suite.sh \
    > "${OUT_ROOT}/logs/${suite}_runner.log" 2>&1 &
  echo $! > "${OUT_ROOT}/pids/${suite}_runner.pid"
  echo "[safe-launch] launched ${suite}: gpu=${gpu} port=${port} pid=$(cat "${OUT_ROOT}/pids/${suite}_runner.pid")"
  sleep 20
done

echo "[safe-launch] all suites launched"
