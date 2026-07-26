#!/usr/bin/env bash
set -euo pipefail

cd .

VERSION="${VERSION:-v1}"
SUITE="${SUITE:-libero_spatial}"
SERVER="${SERVER:-http://127.0.0.1:18080}"
NUM_TRIALS="${NUM_TRIALS:-50}"
TASK_IDS="${TASK_IDS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/causal_pruning_online_eval}"
RUN_NAME="${RUN_NAME:-${VERSION}_${SUITE}_eval}"

if [[ "${VERSION}" == "v2" ]]; then
  SUBDIR="v2_expert_residual"
else
  SUBDIR="v1_self_action"
fi

task_args=()
if [[ -n "${TASK_IDS}" ]]; then
  # shellcheck disable=SC2206
  task_args=(--task_ids ${TASK_IDS})
fi

python "causal_pruning/${SUBDIR}/eval_libero_http.py" \
  --server "${SERVER}" \
  --task_suite_name "${SUITE}" \
  --num_trials_per_task "${NUM_TRIALS}" \
  --output_dir "${OUTPUT_DIR}" \
  --run_name "${RUN_NAME}" \
  "${task_args[@]}"
