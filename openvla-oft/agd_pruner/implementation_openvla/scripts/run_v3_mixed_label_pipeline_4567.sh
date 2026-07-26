#!/usr/bin/env bash
set -euo pipefail

cd .
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

STAMP="${STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/v3_mixed_label_pipeline_${STAMP}}"
CALIB_DIR="${CALIB_DIR:-${PIPELINE_DIR}/calibration}"
LABEL_OUTPUT_DIR="${LABEL_OUTPUT_DIR:-outputs/causal_pruning_v3_mixed_self_residual_labels}"
ORACLE_OUT_ROOT="${ORACLE_OUT_ROOT:-${PIPELINE_DIR}/oracle_mse_v3_mixed}"
V1_ORACLE_ROOT="${V1_ORACLE_ROOT:-outputs/oracle_v1_512}"
V2_ORACLE_ROOT="${V2_ORACLE_ROOT:-outputs/oracle_v2_512}"
RUN_HIGHRISK_ONLINE_AFTER_ORACLE="${RUN_HIGHRISK_ONLINE_AFTER_ORACLE:-1}"
HIGHRISK_GATE_CHECKPOINT="${HIGHRISK_GATE_CHECKPOINT:-outputs/action_causal_set_distill_gate_sweep_extra/acsd_G_globalrank_sw020_lr3e5_h512_e32_p1024/best.pt}"
HIGHRISK_RUN_PREFIX="${HIGHRISK_RUN_PREFIX:-highrisk_fd_sem_mem_acsdG_after_v3}"
HIGHRISK_EVAL_ROOT="${HIGHRISK_EVAL_ROOT:-outputs/highrisk_fd_sem_mem_after_v3_online_eval}"
HIGHRISK_PIPELINE_DIR="${HIGHRISK_PIPELINE_DIR:-${PIPELINE_DIR}/highrisk_fd_sem_mem_online}"
SAMPLES_PER_EPISODE="${SAMPLES_PER_EPISODE:-20}"
CALIB_STATES_PER_SUITE="${CALIB_STATES_PER_SUITE:-512}"
ORACLE_STATES_PER_SUITE="${ORACLE_STATES_PER_SUITE:-512}"
MAX_STATES_PER_SUITE="${MAX_STATES_PER_SUITE:-}"
LAMBDA_MAX="${LAMBDA_MAX:-0.3}"
MID_WEIGHT="${MID_WEIGHT:-0.2}"
OUTLIER_WEIGHT="${OUTLIER_WEIGHT:-0.05}"
GPUS=(${GPUS:-4 5 6 7})
SUITES=(libero_spatial libero_object libero_goal libero_10)

mkdir -p "${PIPELINE_DIR}/logs" "${CALIB_DIR}" "${LABEL_OUTPUT_DIR}"
exec > >(tee -a "${PIPELINE_DIR}/pipeline.log") 2>&1

echo "[V3_MIXED] start $(date -Is)"
echo "[V3_MIXED] PIPELINE_DIR=${PIPELINE_DIR}"
echo "[V3_MIXED] CALIB_DIR=${CALIB_DIR}"
echo "[V3_MIXED] LABEL_OUTPUT_DIR=${LABEL_OUTPUT_DIR}"
echo "[V3_MIXED] ORACLE_OUT_ROOT=${ORACLE_OUT_ROOT}"
echo "[V3_MIXED] GPUS=${GPUS[*]}"
echo "[V3_MIXED] lambda_max=${LAMBDA_MAX} mid=${MID_WEIGHT} outlier=${OUTLIER_WEIGHT}"
echo "[V3_MIXED] RUN_HIGHRISK_ONLINE_AFTER_ORACLE=${RUN_HIGHRISK_ONLINE_AFTER_ORACLE}"

echo "[V3_MIXED] phase 1/2: calibration scan"
pids=()
for i in "${!SUITES[@]}"; do
  suite="${SUITES[$i]}"
  gpu="${GPUS[$i]}"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    python causal_pruning/common/calibrate_mixed_labels.py \
      --suites "${suite}" \
      --output_dir "${CALIB_DIR}/${suite}" \
      --samples_per_episode "${SAMPLES_PER_EPISODE}" \
      --max_states_per_suite "${CALIB_STATES_PER_SUITE}" \
      --device cuda \
      --dtype bf16
  ) > "${PIPELINE_DIR}/logs/calib_${suite}.log" 2>&1 &
  pids+=("$!")
  echo "[V3_MIXED] launched calibration suite=${suite} gpu=${gpu} pid=${pids[-1]}"
done
status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=1
done
if (( status != 0 )); then
  echo "[V3_MIXED][ERROR] calibration failed" >&2
  exit "${status}"
fi

python - <<PY
import json
from pathlib import Path
root = Path("${CALIB_DIR}")
parts = []
for suite_dir in sorted(root.glob("libero_*")):
    p = suite_dir / "mixed_label_calibration_summary.json"
    if p.exists():
        parts.append(json.loads(p.read_text()))
suite_summaries = {}
errors = []
for obj in parts:
    suite_summaries.update(obj.get("suite_summaries", {}))
    q = obj.get("global_residual_error_quantiles", {})
    if q:
        errors.append(q)
# Global quantiles are approximated from per-suite q values for summary
# purposes; generation uses suite quantiles by default.
global_q50 = sum(q.get("q50", 0.0) for q in errors) / max(1, len(errors))
global_q90 = sum(q.get("q90", 1.0) for q in errors) / max(1, len(errors))
merged = {
    "schema_version": "openvla_oft_mixed_label_calibration_v1_merged",
    "suite_summaries": suite_summaries,
    "global_residual_error_quantiles": {"q10": 0.0, "q50": global_q50, "q90": global_q90, "q95": global_q90},
    "recommended": {"lambda_max": ${LAMBDA_MAX}, "mid_weight": ${MID_WEIGHT}, "outlier_weight": ${OUTLIER_WEIGHT}, "use_suite_quantiles": True},
}
out = root / "mixed_label_calibration_summary.json"
out.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
print(f"[V3_MIXED] merged calibration: {out}")
PY

echo "[V3_MIXED] phase 2/2: full mixed label generation"
pids=()
for i in "${!SUITES[@]}"; do
  suite="${SUITES[$i]}"
  gpu="${GPUS[$i]}"
  extra=()
  if [[ -n "${MAX_STATES_PER_SUITE}" ]]; then
    extra+=(--max_states_per_suite "${MAX_STATES_PER_SUITE}")
  fi
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    python causal_pruning/common/generate_mixed_labels.py \
      --suites "${suite}" \
      --output_dir "${LABEL_OUTPUT_DIR}" \
      --calibration_json "${CALIB_DIR}/mixed_label_calibration_summary.json" \
      --samples_per_episode "${SAMPLES_PER_EPISODE}" \
      --lambda_max "${LAMBDA_MAX}" \
      --mid_weight "${MID_WEIGHT}" \
      --outlier_weight "${OUTLIER_WEIGHT}" \
      --no_attention \
      --overwrite \
      --device cuda \
      --dtype bf16 \
      "${extra[@]}"
  ) > "${PIPELINE_DIR}/logs/generate_${suite}.log" 2>&1 &
  pids+=("$!")
  echo "[V3_MIXED] launched generation suite=${suite} gpu=${gpu} pid=${pids[-1]}"
done
status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=1
done
if (( status != 0 )); then
  echo "[V3_MIXED][ERROR] generation failed" >&2
  exit "${status}"
fi

python - <<PY
from pathlib import Path
Path("${LABEL_OUTPUT_DIR}/README_mixed_labels.txt").write_text(
    "V3 mixed self-action + expert-residual gradient labels.\\n"
    "Generated by ${PIPELINE_DIR}.\\n"
    "Training-compatible key: causal_scores_log1p_sum_norm.\\n",
    encoding="utf-8",
)
print("[V3_MIXED] done")
print("[V3_MIXED] labels:", "${LABEL_OUTPUT_DIR}")
PY

echo "[V3_MIXED] phase 3/3: gradient-oracle MSE for mixed labels"
mkdir -p "${ORACLE_OUT_ROOT}/logs"
pids=()
for i in "${!SUITES[@]}"; do
  suite="${SUITES[$i]}"
  gpu="${GPUS[$i]}"
  suite_out="${ORACLE_OUT_ROOT}/${suite}"
  mkdir -p "${suite_out}"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    python causal_pruning/common/eval_oracle_mse.py \
      --label_dir "${LABEL_OUTPUT_DIR}" \
      --suites "${suite}" \
      --num_states "${ORACLE_STATES_PER_SUITE}" \
      --keep_ratios 0.9 0.7 0.5 0.3 0.1 \
      --methods gradient random \
      --output_dir "${suite_out}" \
      --device cuda \
      --dtype bf16
  ) > "${ORACLE_OUT_ROOT}/logs/oracle_${suite}.log" 2>&1 &
  pids+=("$!")
  echo "[V3_MIXED] launched oracle suite=${suite} gpu=${gpu} pid=${pids[-1]}"
done
status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=1
done
if (( status != 0 )); then
  echo "[V3_MIXED][ERROR] oracle MSE failed" >&2
  exit "${status}"
fi

python causal_pruning/common/compare_label_oracle_summaries.py \
  --roots "V1=${V1_ORACLE_ROOT}" "V2=${V2_ORACLE_ROOT}" "V3_mixed=${ORACLE_OUT_ROOT}" \
  --method gradient \
  --output_md "${PIPELINE_DIR}/v3_vs_existing_label_oracle.md" \
  --output_json "${PIPELINE_DIR}/v3_vs_existing_label_oracle.json" || true

python - <<PY
from pathlib import Path
Path("${PIPELINE_DIR}/DONE").write_text("done\\n", encoding="utf-8")
print("[V3_MIXED] oracle comparison:", "${PIPELINE_DIR}/v3_vs_existing_label_oracle.md")
PY

if [[ "${RUN_HIGHRISK_ONLINE_AFTER_ORACLE}" == "1" ]]; then
  echo "[V3_MIXED] phase 4/4: high-risk prune90 online eval on GPUs ${GPUS[*]}"
  if [[ ! -f "${HIGHRISK_GATE_CHECKPOINT}" ]]; then
    echo "[V3_MIXED][ERROR] missing HIGHRISK_GATE_CHECKPOINT=${HIGHRISK_GATE_CHECKPOINT}" >&2
    exit 2
  fi
  GATE_CHECKPOINT="${HIGHRISK_GATE_CHECKPOINT}" \
  RUN_PREFIX="${HIGHRISK_RUN_PREFIX}" \
  EVAL_ROOT="${HIGHRISK_EVAL_ROOT}" \
  PIPELINE_DIR="${HIGHRISK_PIPELINE_DIR}" \
  GPU_IDS="${GPUS[*]}" \
  PORTS="${HIGHRISK_PORTS:-19340 19341 19342 19343}" \
  PRUNE_RATES="0.9" \
  bash causal_pruning/scripts/run_highrisk_fd_sem_mem_online_4gpu.sh

  python - <<PY
from pathlib import Path
Path("${PIPELINE_DIR}/DONE_WITH_HIGHRISK_ONLINE").write_text("done\\n", encoding="utf-8")
print("[V3_MIXED] high-risk online comparison:", "${HIGHRISK_PIPELINE_DIR}/${HIGHRISK_RUN_PREFIX}_online_comparison.md")
PY
fi
