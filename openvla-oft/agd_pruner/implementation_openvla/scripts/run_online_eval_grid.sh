#!/usr/bin/env bash
set -euo pipefail

cd .

VERSION="${VERSION:-v1}"
METHOD="${METHOD:-gate}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-18080}"
NUM_TRIALS="${NUM_TRIALS:-50}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/causal_pruning_online_eval}"
PRUNE_RATES="${PRUNE_RATES:-0.1 0.3 0.5 0.7}"
SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"

if [[ "${METHOD}" == "gate" && -z "${GATE_CHECKPOINT:-}" ]]; then
  echo "GATE_CHECKPOINT is required for METHOD=gate" >&2
  exit 2
fi

for suite in ${SUITES}; do
  for prune in ${PRUNE_RATES}; do
    run="${VERSION}_${METHOD}_${suite}_prune$(python - <<PY
print(int(round(float("${prune}") * 100)))
PY
)"
    log_dir="${OUTPUT_DIR}/logs"
    mkdir -p "${log_dir}"
    server_log="${log_dir}/${run}_server.log"
    client_log="${log_dir}/${run}_client.log"
    echo "[ONLINE_GRID] start server run=${run} suite=${suite} prune=${prune}"
    VERSION="${VERSION}" SUITE="${suite}" METHOD="${METHOD}" PRUNE_RATE="${prune}" GPU_ID="${GPU_ID}" PORT="${PORT}" \
      GATE_CHECKPOINT="${GATE_CHECKPOINT:-}" \
      bash causal_pruning/scripts/start_pruning_policy_server.sh > "${server_log}" 2>&1 &
    server_pid=$!
    sleep 60
    echo "[ONLINE_GRID] start client run=${run}"
    VERSION="${VERSION}" SUITE="${suite}" SERVER="http://127.0.0.1:${PORT}" NUM_TRIALS="${NUM_TRIALS}" \
      OUTPUT_DIR="${OUTPUT_DIR}" RUN_NAME="${run}" \
      bash causal_pruning/scripts/run_libero_http_eval.sh > "${client_log}" 2>&1
    kill "${server_pid}" >/dev/null 2>&1 || true
    wait "${server_pid}" >/dev/null 2>&1 || true
  done
done

if [[ "${VERSION}" == "v2" ]]; then
  SUMMARY_SUBDIR="v2_expert_residual"
else
  SUMMARY_SUBDIR="v1_self_action"
fi

python "causal_pruning/${SUMMARY_SUBDIR}/summarize_online_eval.py" \
  --eval_root "${OUTPUT_DIR}" \
  --output_csv "${OUTPUT_DIR}/${VERSION}_${METHOD}_online_summary.csv" || true
