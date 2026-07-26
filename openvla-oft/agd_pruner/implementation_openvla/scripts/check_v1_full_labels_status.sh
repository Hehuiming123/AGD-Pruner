#!/usr/bin/env bash
set -euo pipefail

ROOT=.
OUT_DIR="${OUT_DIR:-${ROOT}/outputs/causal_pruning_v1_self_action_labels_full}"
LOG_DIR="${LOG_DIR:-${ROOT}/outputs/causal_pruning_v1_self_action_label_logs}"

echo "[V1_LABEL_STATUS] output=${OUT_DIR}"
for suite in libero_spatial libero_object libero_goal libero_10; do
  echo "### ${suite}"
  if [ -f "${LOG_DIR}/${suite}.pid" ]; then
    pid=$(cat "${LOG_DIR}/${suite}.pid")
    if ps -p "${pid}" >/dev/null 2>&1; then
      echo "pid=${pid} running"
    else
      echo "pid=${pid} finished/not-running"
    fi
  fi
  for pid_file in "${LOG_DIR}"/worker_*.pid; do
    [ -f "${pid_file}" ] || continue
    pid=$(cat "${pid_file}")
    if ps -p "${pid}" >/dev/null 2>&1; then
      echo "$(basename "${pid_file}")=${pid} running"
    fi
  done
  if [ -f "${OUT_DIR}/gradient_labels_${suite}_summary.json" ]; then
    python - <<PY
import json
p="${OUT_DIR}/gradient_labels_${suite}_summary.json"
o=json.load(open(p))
print({k:o.get(k) for k in ["suite","num_labels","num_failures","num_candidates","objective","pretrained_checkpoint"]})
PY
  else
    for log in "${LOG_DIR}"/worker_*.log; do
      [ -f "${log}" ] || continue
      if grep -q "suite=${suite}" "${log}"; then
        tail -5 "${log}" || true
      fi
    done
    tail -5 "${LOG_DIR}/${suite}.log" 2>/dev/null || true
  fi
done
