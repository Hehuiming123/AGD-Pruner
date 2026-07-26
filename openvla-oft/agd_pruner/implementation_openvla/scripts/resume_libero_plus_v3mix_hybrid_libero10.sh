#!/usr/bin/env bash
set -euo pipefail
trap 'echo "[LIBERO_PLUS_RESUME][ERROR] line=${LINENO} cmd=${BASH_COMMAND}" >&2' ERR

ROOT=.
OUT_ROOT=${OUT_ROOT:-${ROOT}/outputs/libero_plus_v3mix_hybrid_prune70_20260616_105545}
SUITE=${SUITE:-libero_10}
GPU_ID=${GPU_ID:-7}
PORT=${PORT:-20944}
PRUNE_RATE=${PRUNE_RATE:-0.7}
ORIGINAL_RUN=${ORIGINAL_RUN:-v3mix_hybrid_libero_10_prune70}
PYTHON_BIN=${PYTHON_BIN:-~/miniconda3/envs/openvla-oft/bin/python}

cd "${ROOT}"
ORIGINAL_EPISODES="${OUT_ROOT}/${ORIGINAL_RUN}/episodes.jsonl"
test -s "${ORIGINAL_EPISODES}"

NEXT_TASK="$("${PYTHON_BIN}" - "${ORIGINAL_EPISODES}" <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
ids = {int(row["task_id"]) for row in rows}
task = 0
while task in ids:
    task += 1
print(task)
PY
)"

RESUME_RUN="${RESUME_RUN:-${ORIGINAL_RUN}_resume_${NEXT_TASK}}"
RESUME_LOG_PREFIX="${OUT_ROOT}/logs/${SUITE}_resume_${NEXT_TASK}"
echo "[LIBERO_PLUS_RESUME] original=${ORIGINAL_RUN} completed=$(wc -l < "${ORIGINAL_EPISODES}") next_task=${NEXT_TASK} run=${RESUME_RUN}"

if [ "${NEXT_TASK}" -ge 2519 ]; then
  echo "[LIBERO_PLUS_RESUME] all tasks already present; nothing to do"
  exit 0
fi

SUITE="${SUITE}" \
GPU_ID="${GPU_ID}" \
PORT="${PORT}" \
OUT_ROOT="${OUT_ROOT}" \
PRUNE_RATE="${PRUNE_RATE}" \
TASK_START="${NEXT_TASK}" \
RUN_NAME="${RESUME_RUN}" \
SERVER_LOG="${RESUME_LOG_PREFIX}_server.log" \
EVAL_LOG="${RESUME_LOG_PREFIX}_eval_driver.log" \
bash causal_pruning/scripts/run_libero_plus_v3mix_hybrid_suite.sh

"${PYTHON_BIN}" causal_pruning/scripts/merge_libero_plus_resume.py \
  --original "${ORIGINAL_EPISODES}" \
  --resumed "${OUT_ROOT}/${RESUME_RUN}/episodes.jsonl" \
  --output-dir "${OUT_ROOT}/${ORIGINAL_RUN}" \
  --expected-tasks 2519
