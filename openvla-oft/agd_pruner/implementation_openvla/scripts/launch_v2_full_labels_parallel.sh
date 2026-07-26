#!/usr/bin/env bash
set -euo pipefail

cd .

OUT_DIR="${OUT_DIR:-outputs/causal_pruning_v2_expert_residual_labels_full}"
LOG_DIR="${LOG_DIR:-outputs/causal_pruning_v2_expert_residual_label_logs}"
SAMPLES_PER_EPISODE="${SAMPLES_PER_EPISODE:-20}"
CACHE_OUTPUT_ROOT="${CACHE_OUTPUT_ROOT:-}"
mkdir -p "${LOG_DIR}"
[ -z "${CACHE_OUTPUT_ROOT}" ] || mkdir -p "${CACHE_OUTPUT_ROOT}"

suites=(libero_spatial libero_object libero_goal libero_10)
gpus=(${GPUS:-0 1 2 3})

for i in "${!suites[@]}"; do
  suite="${suites[$i]}"
  gpu="${gpus[$((i % ${#gpus[@]}))]}"
  log="${LOG_DIR}/${suite}.log"
  echo "[V2_LABEL] suite=${suite} gpu=${gpu} log=${log}"
  extra_args=()
  if [ -n "${CACHE_OUTPUT_ROOT}" ]; then
    extra_args+=(--cache_output_dir "${CACHE_OUTPUT_ROOT}/${suite}")
    extra_args+=(--cache_shard_size "${CACHE_SHARD_SIZE:-1024}")
    extra_args+=(--cache_dtype "${CACHE_DTYPE:-fp16}")
  fi
  CUDA_VISIBLE_DEVICES="${gpu}" nohup python causal_pruning/v2_expert_residual/generate_labels.py \
    --suites "${suite}" \
    --samples_per_episode "${SAMPLES_PER_EPISODE}" \
    --output_dir "${OUT_DIR}" \
    --overwrite \
    "${extra_args[@]}" \
    > "${log}" 2>&1 &
  echo $! > "${LOG_DIR}/${suite}.pid"
done

echo "[V2_LABEL] all jobs launched; output=${OUT_DIR}"
