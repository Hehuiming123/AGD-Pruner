#!/usr/bin/env bash
set -euo pipefail

# Wait for the currently running VLA-Cache-style pre-LLM prune50 evaluation
# to finish on GPUs 4-7, then append the missing prune30 evaluation on the
# same GPUs.  Completion is judged by the four suite summary.json files, so the
# watcher does not race with long-running LIBERO clients.

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
WAIT_DIR="${WAIT_DIR:-outputs/vla_cache_prellm_after_4567_20260616_wait_prune30_${STAMP}}"
EVAL_ROOT="${EVAL_ROOT:-outputs/vla_cache_prellm_after_4567_eval_20260615_035325}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/vla_cache_prellm_after_4567_20260616_prune30}"
mkdir -p "${WAIT_DIR}" "${PIPELINE_DIR}/logs" "${EVAL_ROOT}"
echo $$ > "${WAIT_DIR}/watcher.pid"
exec > >(tee -a "${WAIT_DIR}/watcher.log") 2>&1

SUITES=(libero_spatial libero_object libero_goal libero_10)
WAIT_PREFIX="${WAIT_PREFIX:-openvla_oft_vla_cache_prellm_vla_cache_prune}"
WAIT_PRUNE_TAG="${WAIT_PRUNE_TAG:-50}"
WAIT_INTERVAL_S="${WAIT_INTERVAL_S:-120}"
POST_DONE_GRACE_S="${POST_DONE_GRACE_S:-180}"

summaries_done() {
  local suite path
  for suite in "${SUITES[@]}"; do
    path="${EVAL_ROOT}/${WAIT_PREFIX}_${suite}_prune${WAIT_PRUNE_TAG}_50x10tasks/summary.json"
    [[ -f "${path}" ]] || return 1
  done
  return 0
}

print_progress() {
  python - <<'PY'
import json, re
from pathlib import Path
root = Path("outputs/vla_cache_prellm_after_4567_eval_20260615_035325")
prefix = "openvla_oft_vla_cache_prellm_vla_cache_prune"
suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
total_s = total_n = 0
parts = []
for suite in suites:
    d = root / f"{prefix}_{suite}_prune50_50x10tasks"
    sf = d / "summary.json"
    if sf.exists():
        data = json.loads(sf.read_text())
        s = int(data.get("total_successes", data.get("successes", data.get("success", 0))))
        n = int(data.get("total_episodes", data.get("total", data.get("num_trials", 500))))
        status = "DONE"
    else:
        log = d / "eval.log"
        s = n = 0
        if log.exists():
            matches = re.findall(r"task\s+\d+\s+success:\s+(\d+)/(\d+)", log.read_text(errors="ignore"))
            s = sum(int(a) for a, _ in matches)
            n = sum(int(b) for _, b in matches)
        status = "RUN"
    total_s += s
    total_n += n
    parts.append(f"{suite}:{s}/{n}:{status}")
print(" ".join(parts), f"TOTAL:{total_s}/{total_n}={(100*total_s/total_n if total_n else 0):.2f}%")
PY
}

echo "[WATCH_VLA_CACHE_PRUNE30] $(date -Is) waiting for VLA-Cache prune50 summaries"
echo "[WATCH_VLA_CACHE_PRUNE30] EVAL_ROOT=${EVAL_ROOT}"
echo "[WATCH_VLA_CACHE_PRUNE30] next PIPELINE_DIR=${PIPELINE_DIR}"
while ! summaries_done; do
  echo "[WATCH_VLA_CACHE_PRUNE30] $(date -Is) prune50 not complete yet: $(print_progress)"
  sleep "${WAIT_INTERVAL_S}"
done

echo "[WATCH_VLA_CACHE_PRUNE30] $(date -Is) prune50 summaries detected; grace ${POST_DONE_GRACE_S}s"
sleep "${POST_DONE_GRACE_S}"
echo "[WATCH_VLA_CACHE_PRUNE30] $(date -Is) launching VLA-Cache-style pre-LLM prune30 on GPUs 4-7"

GPU_IDS="4 5 6 7" \
PORTS="20840 20841 20842 20843" \
PRUNE_RATES="0.3" \
METHOD="vla_cache_prune" \
SELECTION_POLICY="vla_cache_prune" \
RUN_PREFIX="openvla_oft_vla_cache_prellm" \
EVAL_ROOT="${EVAL_ROOT}" \
PIPELINE_DIR="${PIPELINE_DIR}" \
NUM_TRIALS="${NUM_TRIALS:-50}" \
bash causal_pruning/scripts/run_training_free_selector_online_eval_4gpu.sh

echo "[WATCH_VLA_CACHE_PRUNE30] $(date -Is) ALL DONE"
