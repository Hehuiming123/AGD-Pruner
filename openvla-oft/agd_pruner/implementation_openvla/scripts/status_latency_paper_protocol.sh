#!/usr/bin/env bash
set -euo pipefail

ROOT="."
cd "${ROOT}"

PIPELINE_DIR="${1:-${PIPELINE_DIR:-}}"
if [[ -z "${PIPELINE_DIR}" ]]; then
  PIPELINE_DIR="$(ls -td outputs/latency_paper_protocol_* 2>/dev/null | head -1 || true)"
fi
if [[ -z "${PIPELINE_DIR}" || ! -d "${PIPELINE_DIR}" ]]; then
  echo "[LATENCY-STATUS] no pipeline directory found"
  exit 1
fi

EVAL_ROOT="${PIPELINE_DIR}/eval"
EXPECTED_METHODS="${BENCH_METHODS:-ours fastv vla_iap vla_adp specprune_vla vla_pruner vla_cache}"
SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"
PRUNE_RATES="${PRUNE_RATES:-0.3 0.5 0.7 0.9}"
TASK_IDS="${TASK_IDS:-0}"
NUM_TRIALS="${NUM_TRIALS:-10}"

completed="$(find "${EVAL_ROOT}" -mindepth 2 -maxdepth 2 -name summary.json 2>/dev/null | wc -l | tr -d ' ')"
expected=$(( $(wc -w <<<"${EXPECTED_METHODS}") * $(wc -w <<<"${SUITES}") * $(wc -w <<<"${PRUNE_RATES}") ))
if [[ "${RUN_FULL_BASELINE:-1}" == "1" ]]; then
  expected=$(( expected + $(wc -w <<<"${SUITES}") ))
fi
rollout_expected=$(( $(wc -w <<<"${EXPECTED_METHODS}") * $(wc -w <<<"${SUITES}") * $(wc -w <<<"${PRUNE_RATES}") * $(wc -w <<<"${TASK_IDS}") * NUM_TRIALS ))

echo "[LATENCY-STATUS] pipeline: ${PIPELINE_DIR}"
echo "[LATENCY-STATUS] completed run summaries: ${completed}/${expected}"
echo "[LATENCY-STATUS] expected method rollout count: ${rollout_expected}"
if [[ -f "${PIPELINE_DIR}/DONE" ]]; then
  echo "[LATENCY-STATUS] DONE marker present"
fi
if [[ -f "${PIPELINE_DIR}/backend_manifest.csv" ]]; then
  echo "[LATENCY-STATUS] backend manifest:"
  column -s, -t "${PIPELINE_DIR}/backend_manifest.csv" 2>/dev/null || cat "${PIPELINE_DIR}/backend_manifest.csv"
fi
if [[ -f "${PIPELINE_DIR}/pipeline.log" ]]; then
  echo "[LATENCY-STATUS] latest pipeline log:"
  tail -n 30 "${PIPELINE_DIR}/pipeline.log"
elif [[ -f "${PIPELINE_DIR}/watcher.log" ]]; then
  echo "[LATENCY-STATUS] latest watcher log:"
  tail -n 30 "${PIPELINE_DIR}/watcher.log"
fi
