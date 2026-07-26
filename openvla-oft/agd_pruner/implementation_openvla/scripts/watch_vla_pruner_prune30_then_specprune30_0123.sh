#!/usr/bin/env bash
set -euo pipefail

# Wait for the currently running VLA-Pruner-style pre-LLM prune30 evaluation
# to finish on GPUs 0-3, then append the missing SpecPrune pre-LLM prune30
# evaluation on the same GPUs.  The SpecPrune results are written into the
# existing SpecPrune eval root so the prune30 row sits with prune50/70/90.

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
WAIT_DIR="${WAIT_DIR:-outputs/vla_pruner_prellm_after_0123_20260616_wait_specprune30_${STAMP}}"
WAIT_EVAL_ROOT="${WAIT_EVAL_ROOT:-outputs/vla_pruner_prellm_after_0123_eval_20260615_050200}"
SPEC_EVAL_ROOT="${SPEC_EVAL_ROOT:-outputs/specprune_prellm_after_4567_eval_20260614_083349}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/specprune_prellm_after_0123_20260616_prune30}"
mkdir -p "${WAIT_DIR}" "${PIPELINE_DIR}/logs" "${SPEC_EVAL_ROOT}"
echo $$ > "${WAIT_DIR}/watcher.pid"
exec > >(tee -a "${WAIT_DIR}/watcher.log") 2>&1

SUITES=(libero_spatial libero_object libero_goal libero_10)
WAIT_PREFIX="${WAIT_PREFIX:-openvla_oft_vla_pruner_prellm_vla_pruner}"
WAIT_PRUNE_TAG="${WAIT_PRUNE_TAG:-30}"
WAIT_INTERVAL_S="${WAIT_INTERVAL_S:-120}"
POST_DONE_GRACE_S="${POST_DONE_GRACE_S:-180}"

summaries_done() {
  local suite path
  for suite in "${SUITES[@]}"; do
    path="${WAIT_EVAL_ROOT}/${WAIT_PREFIX}_${suite}_prune${WAIT_PRUNE_TAG}_50x10tasks/summary.json"
    [[ -f "${path}" ]] || return 1
  done
  return 0
}

print_progress() {
  python - <<'PY'
import json, re
from pathlib import Path
root = Path("outputs/vla_pruner_prellm_after_0123_eval_20260615_050200")
prefix = "openvla_oft_vla_pruner_prellm_vla_pruner"
suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
total_s = total_n = 0
parts = []
for suite in suites:
    d = root / f"{prefix}_{suite}_prune30_50x10tasks"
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

echo "[WATCH_SPECPRUNE30_AFTER_VLAPRUNER30] $(date -Is) waiting for VLA-Pruner prune30 summaries"
echo "[WATCH_SPECPRUNE30_AFTER_VLAPRUNER30] WAIT_EVAL_ROOT=${WAIT_EVAL_ROOT}"
echo "[WATCH_SPECPRUNE30_AFTER_VLAPRUNER30] SPEC_EVAL_ROOT=${SPEC_EVAL_ROOT}"
while ! summaries_done; do
  echo "[WATCH_SPECPRUNE30_AFTER_VLAPRUNER30] $(date -Is) VLA-Pruner prune30 not complete yet: $(print_progress)"
  sleep "${WAIT_INTERVAL_S}"
done

echo "[WATCH_SPECPRUNE30_AFTER_VLAPRUNER30] $(date -Is) VLA-Pruner prune30 summaries detected; grace ${POST_DONE_GRACE_S}s"
sleep "${POST_DONE_GRACE_S}"
echo "[WATCH_SPECPRUNE30_AFTER_VLAPRUNER30] $(date -Is) launching SpecPrune pre-LLM prune30 on GPUs 0-3"

GPU_IDS="0 1 2 3" \
PORTS="20940 20941 20942 20943" \
PRUNE_RATES="0.3" \
METHOD="specprune_vla" \
SELECTION_POLICY="specprune_vla" \
RUN_PREFIX="openvla_oft_specprune_prellm" \
EVAL_ROOT="${SPEC_EVAL_ROOT}" \
PIPELINE_DIR="${PIPELINE_DIR}" \
NUM_TRIALS="${NUM_TRIALS:-50}" \
TF_GLOBAL_GAMMA="${TF_GLOBAL_GAMMA:-0.85}" \
TF_GLOBAL_WEIGHT="${TF_GLOBAL_WEIGHT:-0.45}" \
TF_LOCAL_WEIGHT="${TF_LOCAL_WEIGHT:-0.40}" \
TF_DYNAMIC_WEIGHT="${TF_DYNAMIC_WEIGHT:-0.15}" \
TF_GEOMETRY_WEIGHT="${TF_GEOMETRY_WEIGHT:-0.05}" \
TF_LAMBDA_REDUNDANCY="${TF_LAMBDA_REDUNDANCY:-0.03}" \
TF_CANDIDATE_RATIO="${TF_CANDIDATE_RATIO:-2.0}" \
TF_MIN_VIEW_SHARE="${TF_MIN_VIEW_SHARE:-0.15}" \
TF_MAX_VIEW_SHARE="${TF_MAX_VIEW_SHARE:-0.85}" \
bash causal_pruning/scripts/run_training_free_selector_online_eval_4gpu.sh

echo "[WATCH_SPECPRUNE30_AFTER_VLAPRUNER30] $(date -Is) ALL DONE"
