#!/usr/bin/env bash
set -euo pipefail

# Safe 4-GPU LIBERO-Plus launcher for the prune70 configuration that best
# matched our standard LIBERO results:
#
#   V3 mixed-label Gate
#   + evidence-soft safeguard
#   + bounded causal-mass view budget
#   + hybrid tail repair
#
# It does NOT start automatically.  Run this script manually when GPUs 4-7 are
# available.

cd .

CHECKPOINT="${CHECKPOINT:-checkpoints/openvla_oft/libero_all}"
GATE_CHECKPOINT="${GATE_CHECKPOINT:-outputs/causal_pruning_v3mix_pure20_conservative_evidence/gate_sweep/v3mix_pure20_B_allrank_lr5e5_p1024/best.pt}"
PRUNE_RATE="${PRUNE_RATE:-0.7}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-1}"
OUT_ROOT="${OUT_ROOT:-./outputs/libero_plus_v3mix_hybrid_prune70_$(date +%Y%m%d_%H%M%S)}"
ALLOW_BUSY="${ALLOW_BUSY:-0}"
MAX_BUSY_MIB="${MAX_BUSY_MIB:-200}"

suites=(libero_spatial libero_object libero_goal libero_10)
gpus=(4 5 6 7)
ports=(20940 20941 20942 20943)

if [[ "${ALLOW_BUSY}" != "1" ]]; then
  for gpu in "${gpus[@]}"; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${gpu}" | tr -d ' ')
    if (( used > MAX_BUSY_MIB )); then
      echo "[v3mix-plus-launch] GPU ${gpu} is busy (${used} MiB > ${MAX_BUSY_MIB} MiB). Refusing to start." >&2
      echo "[v3mix-plus-launch] Set ALLOW_BUSY=1 only if this is intentional." >&2
      exit 3
    fi
  done
fi

mkdir -p "${OUT_ROOT}/logs" "${OUT_ROOT}/pids"
echo "${OUT_ROOT}" > outputs/libero_plus_v3mix_hybrid_latest_dir.txt

echo "[v3mix-plus-launch] output: ${OUT_ROOT}"
echo "[v3mix-plus-launch] checkpoint: ${CHECKPOINT}"
echo "[v3mix-plus-launch] gate: ${GATE_CHECKPOINT}"
echo "[v3mix-plus-launch] prune_rate: ${PRUNE_RATE}"
echo "[v3mix-plus-launch] trials/task: ${NUM_TRIALS_PER_TASK}"

for i in "${!suites[@]}"; do
  suite=${suites[$i]}
  gpu=${gpus[$i]}
  port=${ports[$i]}
  run_name="v3mix_hybrid_${suite}_prune70"
  nohup env -u CONDA_PREFIX -u LD_LIBRARY_PATH \
    SUITE="${suite}" \
    GPU_ID="${gpu}" \
    PORT="${port}" \
    OUT_ROOT="${OUT_ROOT}" \
    RUN_NAME="${run_name}" \
    NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK}" \
    CHECKPOINT="${CHECKPOINT}" \
    GATE_CHECKPOINT="${GATE_CHECKPOINT}" \
    PRUNE_RATE="${PRUNE_RATE}" \
    bash causal_pruning/scripts/run_libero_plus_v3mix_hybrid_suite.sh \
    > "${OUT_ROOT}/logs/${suite}_runner.log" 2>&1 &
  echo $! > "${OUT_ROOT}/pids/${suite}_runner.pid"
  echo "[v3mix-plus-launch] launched ${suite}: gpu=${gpu} port=${port} pid=$(cat "${OUT_ROOT}/pids/${suite}_runner.pid")"
  sleep 20
done

echo "[v3mix-plus-launch] all suites launched"
