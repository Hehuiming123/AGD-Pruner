#!/usr/bin/env bash
set -euo pipefail

# Unified HTTP client for standard LIBERO and LIBERO-Plus.
# For LIBERO-Plus, launch this script inside the LIBERO-Plus env/PYTHONPATH so
# ``import libero`` resolves to the LIBERO-Plus checkout.  The policy server can
# stay in the OpenVLA-OFT/project env because communication is HTTP.

cd .

VERSION="${VERSION:-v1}"
BENCHMARK_FAMILY="${BENCHMARK_FAMILY:-auto}"  # auto | libero | libero_plus
SUITE="${SUITE:-libero_spatial}"
SERVER="${SERVER:-http://127.0.0.1:18080}"
NUM_TRIALS="${NUM_TRIALS:-50}"
TASK_IDS="${TASK_IDS:-}"
TASK_START="${TASK_START:-}"
TASK_END="${TASK_END:-}"
MAX_STEPS="${MAX_STEPS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/causal_pruning_unified_eval}"
RUN_NAME="${RUN_NAME:-${VERSION}_${BENCHMARK_FAMILY}_${SUITE}_eval}"

if [[ "${VERSION}" == "v2" ]]; then
  SUBDIR="v2_expert_residual"
else
  SUBDIR="v1_self_action"
fi

task_args=()
if [[ -n "${TASK_IDS}" ]]; then
  # shellcheck disable=SC2206
  task_args+=(--task_ids ${TASK_IDS})
fi
if [[ -n "${TASK_START}" ]]; then
  task_args+=(--task_start "${TASK_START}")
fi
if [[ -n "${TASK_END}" ]]; then
  task_args+=(--task_end "${TASK_END}")
fi
if [[ -n "${MAX_STEPS}" ]]; then
  task_args+=(--max_steps "${MAX_STEPS}")
fi

python "causal_pruning/${SUBDIR}/eval_libero_http.py" \
  --server "${SERVER}" \
  --benchmark_family "${BENCHMARK_FAMILY}" \
  --task_suite_name "${SUITE}" \
  --num_trials_per_task "${NUM_TRIALS}" \
  --output_dir "${OUTPUT_DIR}" \
  --run_name "${RUN_NAME}" \
  "${task_args[@]}"

