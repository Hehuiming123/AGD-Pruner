#!/usr/bin/env bash
set -euo pipefail

cd .

OUT_DIR="${OUT_DIR:-outputs/causal_pruning_v1_self_action_labels_full}"
LOG_DIR="${LOG_DIR:-outputs/causal_pruning_v1_self_action_label_logs}"
SAMPLES_PER_EPISODE="${SAMPLES_PER_EPISODE:-20}"
CACHE_OUTPUT_ROOT="${CACHE_OUTPUT_ROOT:-}"
mkdir -p "${LOG_DIR}"
[ -z "${CACHE_OUTPUT_ROOT}" ] || mkdir -p "${CACHE_OUTPUT_ROOT}"

suites=(libero_spatial libero_object libero_goal libero_10)
gpu_groups=(${GPU_GROUPS:-"4,5" "6,7"})

declare -A ckpts
ckpts[libero_spatial]="checkpoints/openvla_oft/libero_spatial"
ckpts[libero_object]="checkpoints/openvla_oft/libero_object"
ckpts[libero_goal]="checkpoints/openvla_oft/libero_goal"
ckpts[libero_10]="checkpoints/openvla_oft/libero_10"

queue_dir="${LOG_DIR}/queues"
rm -rf "${queue_dir}"
mkdir -p "${queue_dir}"
for i in "${!gpu_groups[@]}"; do
  : > "${queue_dir}/worker_${i}.txt"
done
for i in "${!suites[@]}"; do
  echo "${suites[$i]}" >> "${queue_dir}/worker_$((i % ${#gpu_groups[@]})).txt"
done

for i in "${!gpu_groups[@]}"; do
  gpu_group="${gpu_groups[$i]}"
  worker_log="${LOG_DIR}/worker_${i}_gpu_${gpu_group//,/}.log"
  echo "[V1_LABEL] worker=${i} gpu_group=${gpu_group} suites=$(tr '\n' ' ' < "${queue_dir}/worker_${i}.txt") log=${worker_log}"
  (
    while read -r suite; do
      [ -n "${suite}" ] || continue
      echo "[V1_LABEL] start suite=${suite} gpu_group=${gpu_group} ckpt=${ckpts[$suite]}"
      extra_args=()
      if [ -n "${CACHE_OUTPUT_ROOT}" ]; then
        extra_args+=(--cache_output_dir "${CACHE_OUTPUT_ROOT}/${suite}")
        extra_args+=(--cache_shard_size "${CACHE_SHARD_SIZE:-1024}")
        extra_args+=(--cache_dtype "${CACHE_DTYPE:-fp16}")
      fi
      CUDA_VISIBLE_DEVICES="${gpu_group}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        python causal_pruning/v1_self_action/generate_labels.py \
          --suites "${suite}" \
          --samples_per_episode "${SAMPLES_PER_EPISODE}" \
          --output_dir "${OUT_DIR}" \
          --pretrained_checkpoint "${ckpts[$suite]}" \
          --overwrite \
          "${extra_args[@]}"
      echo "[V1_LABEL] done suite=${suite}"
    done < "${queue_dir}/worker_${i}.txt"
  ) > "${worker_log}" 2>&1 &
  echo $! > "${LOG_DIR}/worker_${i}.pid"
done

echo "[V1_LABEL] all jobs launched; output=${OUT_DIR}"
