#!/usr/bin/env bash
set -euo pipefail

# V3 mixed-label pure Gate training + conservative evidence-risk eval.
#
# This pipeline is intentionally separate from the 0-3 V1-new long-training
# pipeline.  It uses the V3 mixed causal labels (V1 self-action + V2
# expert-residual, already fused in the label directory) to train a plain Gate:
#
#   - no ACSD / MMR subset teacher
#   - no RiskHead
#   - no second-stage VLA finetuning
#
# After training, it runs offline MSE to pick a checkpoint.  Online evaluation is
# optional and waits until the requested 4-GPU set is actually free, so launching
# this script now does not steal GPU7 from LIBERO-Plus.

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"
export GATE_TORCH_NUM_THREADS="${GATE_TORCH_NUM_THREADS:-8}"

LABEL_DIR="${LABEL_DIR:-outputs/causal_pruning_v3_mixed_self_residual_labels}"
CACHE_DIR="${CACHE_DIR:-outputs/causal_pruning_v3_mixed_feature_cache_full}"
RUN_ROOT="${RUN_ROOT:-outputs/causal_pruning_v3mix_pure20_conservative_evidence}"
GATE_ROOT="${GATE_ROOT:-${RUN_ROOT}/gate_sweep}"
OFFLINE_ROOT="${OFFLINE_ROOT:-${RUN_ROOT}/offline_mse}"
ONLINE_EVAL_ROOT="${ONLINE_EVAL_ROOT:-${RUN_ROOT}/online_eval}"
PIPELINE_DIR="${PIPELINE_DIR:-${RUN_ROOT}/pipeline}"

# Training/offline use only the currently free cards.  Online needs four suites,
# so by default it waits for GPU7 later.
TRAIN_GPUS=(${TRAIN_GPUS:-4 5 6})
ONLINE_GPUS=(${ONLINE_GPUS:-4 5 6 7})
ONLINE_PORTS=(${ONLINE_PORTS:-20840 20841 20842 20843})

EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-64}"
HIDDEN_DIM="${HIDDEN_DIM:-512}"
MAX_VAL_SAMPLES="${MAX_VAL_SAMPLES:-8192}"
NUM_STATES="${NUM_STATES:-512}"
NUM_TRIALS="${NUM_TRIALS:-50}"
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5 0.3 0.1}"

# Keep this enabled if you want the selected V3 checkpoint to be evaluated
# automatically after GPU7 is free.  Set RUN_ONLINE=0 for train+offline only.
RUN_ONLINE="${RUN_ONLINE:-1}"

mkdir -p "${PIPELINE_DIR}/logs" "${GATE_ROOT}" "${OFFLINE_ROOT}" "${ONLINE_EVAL_ROOT}"
echo $$ > "${PIPELINE_DIR}/pipeline.pid"
exec > >(tee -a "${PIPELINE_DIR}/pipeline.log") 2>&1

echo "[V3MIX_PURE20] start $(date -Is)"
echo "[V3MIX_PURE20] LABEL_DIR=${LABEL_DIR}"
echo "[V3MIX_PURE20] CACHE_DIR=${CACHE_DIR}"
echo "[V3MIX_PURE20] GATE_ROOT=${GATE_ROOT}"
echo "[V3MIX_PURE20] OFFLINE_ROOT=${OFFLINE_ROOT}"
echo "[V3MIX_PURE20] TRAIN_GPUS=${TRAIN_GPUS[*]}"
echo "[V3MIX_PURE20] ONLINE_GPUS=${ONLINE_GPUS[*]} RUN_ONLINE=${RUN_ONLINE}"

if [[ ! -f "${LABEL_DIR}/STRICT_VALIDATION.json" ]]; then
  echo "[V3MIX_PURE20][ERROR] missing strict validation: ${LABEL_DIR}/STRICT_VALIDATION.json" >&2
  exit 2
fi
if [[ ! -f "${CACHE_DIR}/index.json" ]]; then
  echo "[V3MIX_PURE20][ERROR] missing feature cache: ${CACHE_DIR}/index.json" >&2
  exit 2
fi

train_one() {
  local gpu="$1"; shift
  local run="$1"; shift
  local lr="$1"; shift
  local strategy="$1"; shift
  local pairs="$1"; shift
  local keep_weights="$1"; shift
  local warmup="$1"; shift

  if [[ -f "${GATE_ROOT}/${run}/epoch_$(printf "%03d" "${EPOCHS}").pt" ]]; then
    echo "[V3MIX_PURE20][TRAIN] skip completed ${run}"
    return 0
  fi
  if [[ -d "${GATE_ROOT}/${run}" ]]; then
    echo "[V3MIX_PURE20][TRAIN] removing partial run without epoch_${EPOCHS}: ${run}"
  fi
  rm -rf "${GATE_ROOT:?}/${run}"
  mkdir -p "${GATE_ROOT}/${run}"
  echo "[V3MIX_PURE20][TRAIN] gpu=${gpu} run=${run} lr=${lr} strategy=${strategy} pairs=${pairs}"
  CUDA_VISIBLE_DEVICES="${gpu}" python causal_pruning/v1_self_action/train_gate_streaming.py \
    --cache_dir "${CACHE_DIR}" \
    --output_dir "${GATE_ROOT}" \
    --run_name "${run}" \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --lr "${lr}" \
    --weight_decay 1e-4 \
    --warmup_ratio "${warmup}" \
    --hidden_dim "${HIDDEN_DIM}" \
    --dropout 0.1 \
    --dist_weight 0.0 \
    --pairs_per_camera "${pairs}" \
    --rank_margin 0.05 \
    --rank_strategy "${strategy}" \
    --rank_scope global \
    --keep_ratios "0.9,0.7,0.5,0.3,0.1" \
    --keep_weights "${keep_weights}" \
    --rank_temperature 0.2 \
    --boundary_width 0.15 \
    --boundary_boost 4.0 \
    --gap_weight 1.0 \
    --log_every 10 \
    --max_val_samples "${MAX_VAL_SAMPLES}" \
    --save_every_epoch \
    > "${PIPELINE_DIR}/logs/train_${run}.log" 2>&1
}

# Three configs to compare with the V1 0-3 sweep:
#   A: boundary-aware multi-keep, higher LR
#   B: global all-pair ranking, higher LR
#   C: global all-pair ranking, slightly steadier LR
RUNS=(
  "v3mix_pure20_A_multikeep_lr5e5_p512:5e-5:multi_keep_boundary:512:0.05,0.15,0.30,0.50,0.70:0.04"
  "v3mix_pure20_B_allrank_lr5e5_p1024:5e-5:all_rank_pairwise:1024:0.10,0.15,0.20,0.25,0.30:0.04"
  "v3mix_pure20_C_allrank_lr3e5_p1024:3e-5:all_rank_pairwise:1024:0.10,0.15,0.20,0.25,0.30:0.04"
)

echo "[V3MIX_PURE20] launching training sweep"
pids=()
for i in "${!RUNS[@]}"; do
  IFS=":" read -r run lr strategy pairs keep_weights warmup <<< "${RUNS[$i]}"
  gpu="${TRAIN_GPUS[$(( i % ${#TRAIN_GPUS[@]} ))]}"
  train_one "${gpu}" "${run}" "${lr}" "${strategy}" "${pairs}" "${keep_weights}" "${warmup}" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "${pid}" || status=1; done
[[ "${status}" == "0" ]] || { echo "[V3MIX_PURE20][ERROR] training failed" >&2; exit 3; }

offline_one() {
  local gpu="$1"; shift
  local run="$1"; shift
  local ckpt="${GATE_ROOT}/${run}/best.pt"
  local out="${OFFLINE_ROOT}/${run}"
  if [[ -f "${out}/oracle_summary.json" ]]; then
    echo "[V3MIX_PURE20][OFFLINE] skip completed ${run}"
    return 0
  fi
  rm -rf "${out}"
  mkdir -p "${out}"
  echo "[V3MIX_PURE20][OFFLINE] gpu=${gpu} run=${run}"
  CUDA_VISIBLE_DEVICES="${gpu}" python causal_pruning/v1_self_action/eval_oracle_mse.py \
    --label_dir "${LABEL_DIR}" \
    --num_states "${NUM_STATES}" \
    --keep_ratios 0.9 0.7 0.5 0.3 0.1 \
    --methods gate gate_guarded gradient random \
    --gate_checkpoint "${ckpt}" \
    --risk_mode evidence_soft \
    --risk_active_threshold 0.0 \
    --risk_scale_by_prune \
    --risk_prune_reference 0.70 \
    --risk_prune_power 2.0 \
    --risk_module_active_threshold 0.20 \
    --conditional_min_prune_for_safeguard 0.0 \
    --conditional_min_prune_for_semantic 0.0 \
    --min_view_budget_share 0.40 \
    --view_max_budget_share 0.60 \
    --conditional_spatial_threshold 0.25 \
    --semantic_anchor_ratio 0.04 \
    --semantic_iou_threshold 0.25 \
    --lambda_redundancy 0.035 \
    --candidate_ratio 1.5 \
    --output_dir "${out}" \
    > "${PIPELINE_DIR}/logs/offline_${run}.log" 2>&1
}

echo "[V3MIX_PURE20] launching offline MSE"
pids=()
for i in "${!RUNS[@]}"; do
  IFS=":" read -r run _ <<< "${RUNS[$i]}"
  gpu="${TRAIN_GPUS[$(( i % ${#TRAIN_GPUS[@]} ))]}"
  offline_one "${gpu}" "${run}" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "${pid}" || status=1; done
[[ "${status}" == "0" ]] || { echo "[V3MIX_PURE20][ERROR] offline MSE failed" >&2; exit 4; }

BEST_RUN="$(
OFFLINE_ROOT="${OFFLINE_ROOT}" python - <<'PY'
import json, math, os
from pathlib import Path
root = Path(os.environ["OFFLINE_ROOT"])
best = None
rows = []
for summary in root.glob("*/oracle_summary.json"):
    run = summary.parent.name
    data = json.loads(summary.read_text())
    table = data.get("summary", {})
    guarded, gate = [], []
    if isinstance(table, dict):
        for key, row in table.items():
            if not isinstance(row, dict):
                continue
            mse = float(row.get("mse", math.inf))
            if "/gate_guarded/" in key:
                guarded.append(mse)
            elif "/gate/" in key:
                gate.append(mse)
    vals = guarded or gate
    metric = sum(vals) / len(vals) if vals else math.inf
    rows.append((metric, run))
rows.sort()
if not rows:
    raise SystemExit("no offline summaries")
sel = rows[:2]
Path(root.parent, "pipeline", "selected_top2.txt").write_text(
    "\n".join(f"{run} metric_mean_mse={metric:.8g}" for metric, run in sel) + "\n",
    encoding="utf-8",
)
print(sel[0][1])
PY
)"
BEST_GATE="${GATE_ROOT}/${BEST_RUN}/best.pt"
echo "[V3MIX_PURE20] selected BEST_RUN=${BEST_RUN}"
echo "[V3MIX_PURE20] BEST_GATE=${BEST_GATE}"
echo "${BEST_RUN}" > "${PIPELINE_DIR}/selected_run.txt"
echo "${BEST_GATE}" > "${PIPELINE_DIR}/selected_gate.txt"

wait_gpu_free() {
  local gpu="$1"
  while true; do
    local used
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${gpu}" | tr -d ' ')"
    if [[ "${used}" -lt 1000 ]]; then
      return 0
    fi
    echo "[V3MIX_PURE20] waiting for GPU${gpu} to be free; memory.used=${used}MiB"
    sleep 300
  done
}

if [[ "${RUN_ONLINE}" == "1" ]]; then
  echo "[V3MIX_PURE20] waiting for online GPUs before evaluation: ${ONLINE_GPUS[*]}"
  for gpu in "${ONLINE_GPUS[@]}"; do
    wait_gpu_free "${gpu}"
  done
  echo "[V3MIX_PURE20] starting conservative evidence-risk online eval"
  RUN_PREFIX="v3mix_pure20_evidence_${BEST_RUN}" \
  EVAL_ROOT="${ONLINE_EVAL_ROOT}" \
  PIPELINE_DIR="${PIPELINE_DIR}/online" \
  GATE_CHECKPOINT="${BEST_GATE}" \
  GPU_IDS="${ONLINE_GPUS[*]}" \
  PORTS="${ONLINE_PORTS[*]}" \
  PRUNE_RATES="${PRUNE_RATES}" \
  NUM_TRIALS="${NUM_TRIALS}" \
  RISK_MODE="evidence_soft" \
  RISK_ACTIVE_THRESHOLD="0.0" \
  RISK_SCALE_BY_PRUNE="1" \
  RISK_PRUNE_REFERENCE="0.70" \
  RISK_PRUNE_POWER="2.0" \
  RISK_MODULE_ACTIVE_THRESHOLD="0.20" \
  ENABLE_VIEW_COMPLEMENT="1" \
  ENABLE_REDUNDANCY="1" \
  ENABLE_SEMANTIC_ANCHOR="1" \
  VIEW_MIN_BUDGET_SHARE="0.40" \
  VIEW_MAX_BUDGET_SHARE="0.60" \
  REDUNDANCY_MODE="spatial_nms" \
  LAMBDA_REDUNDANCY="0.035" \
  CANDIDATE_RATIO="1.5" \
  CONDITIONAL_SPATIAL_THRESHOLD="0.25" \
  SEMANTIC_ANCHOR_RATIO="0.04" \
  SEMANTIC_IOU_THRESHOLD="0.25" \
  CONDITIONAL_MIN_PRUNE_FOR_SAFEGUARD="0.0" \
  CONDITIONAL_MIN_PRUNE_FOR_SEMANTIC="0.0" \
  bash causal_pruning/scripts/run_action_causal_set_online_eval_4gpu.sh
else
  echo "[V3MIX_PURE20] RUN_ONLINE=0, stop after train+offline."
fi

echo "[V3MIX_PURE20] done $(date -Is)"
