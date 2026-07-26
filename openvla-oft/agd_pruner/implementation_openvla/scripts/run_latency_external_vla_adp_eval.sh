#!/usr/bin/env bash
set -euo pipefail

# Run VLA-ADP through its local open-source implementation.

ROOT=".."
ADP_ROOT="${ADP_ROOT:-${ROOT}/VLA-ADP}"

source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${ADP_ROOT}:${PYTHONPATH:-}"

SUITE="${SUITE:?SUITE is required}"
PRUNE_RATE="${PRUNE_RATE:-0.7}"
GPU_ID="${GPU_ID:-0}"
TASK_IDS="${TASK_IDS:-0}"
NUM_TRIALS="${NUM_TRIALS:-10}"
OUTPUT_DIR="${OUTPUT_DIR:?OUTPUT_DIR is required}"
RUN_NAME="${RUN_NAME:?RUN_NAME is required}"
if [[ "${OUTPUT_DIR}" != /* ]]; then
  OUTPUT_DIR="${ROOT}/openvla-oft/${OUTPUT_DIR}"
fi

case "${SUITE}" in
  libero_spatial) CKPT="${LIBERO_SPATIAL_CKPT:-checkpoints/openvla_oft/libero_spatial}" ;;
  libero_object) CKPT="${LIBERO_OBJECT_CKPT:-checkpoints/openvla_oft/libero_object}" ;;
  libero_goal) CKPT="${LIBERO_GOAL_CKPT:-checkpoints/openvla_oft/libero_goal}" ;;
  libero_10) CKPT="${LIBERO_10_CKPT:-checkpoints/openvla_oft/libero_10}" ;;
  *) echo "[VLA-ADP][ERROR] unknown suite: ${SUITE}" >&2; exit 2 ;;
esac

if [[ ! -d "${ADP_ROOT}" ]]; then
  echo "[VLA-ADP][ERROR] missing ADP_ROOT=${ADP_ROOT}" >&2
  exit 2
fi
if [[ ! -e "${CKPT}" ]]; then
  echo "[VLA-ADP][ERROR] missing checkpoint for ${SUITE}: ${CKPT}" >&2
  exit 2
fi

RUN_DIR="${OUTPUT_DIR}/${RUN_NAME}"
mkdir -p "${RUN_DIR}"
QK_CONFIG="${RUN_DIR}/adp_qk_config.json"

python - <<PY
import json
from pathlib import Path
prune = float("${PRUNE_RATE}")
keep = max(0.0, min(1.0, 1.0 - prune))
cfg = {
    "qk_keep_enabled": True,
    "qk_layer": int("${ADP_QK_LAYER:-0}"),
    "qk_keep_ratio": keep,
    "qk_debug": False,
    "qk_log_topk": 16,
    "num_trials_per_task": int("${NUM_TRIALS}"),
    "task_ids": "${TASK_IDS}",
    "use_dynamic_visual_strategy": True,
    "decision_method": "${ADP_DECISION_METHOD:-avg}",
    "adjacent_variant": "${ADP_ADJACENT_VARIANT:-classic}",
    "adjacent_extrema_window": int("${ADP_ADJACENT_EXTREMA_WINDOW:-3}"),
    "adjacent_lookback": int("${ADP_ADJACENT_LOOKBACK:-2}"),
    "adjacent_last_state": False,
    "initial_state": int("${ADP_INITIAL_STATE:-0}"),
    "delta_method": "${ADP_DELTA_METHOD:-net}",
    "L_eff": float("${ADP_L_EFF:-0.15}"),
    "limit_consecutive_pruned_enabled": True,
    "limit_max_consecutive_pruned": int("${ADP_LIMIT_MAX_CONSECUTIVE_PRUNED:-3}"),
}
Path("${QK_CONFIG}").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
PY

cd "${ADP_ROOT}"
echo "[VLA-ADP] start suite=${SUITE} prune=${PRUNE_RATE} gpu=${GPU_ID} run=${RUN_NAME} $(date -Is)"
CUDA_VISIBLE_DEVICES="${GPU_ID}" python experiments/robot/libero/run_libero_eval_prune_v2.py \
  --pretrained_checkpoint "${CKPT}" \
  --task_suite_name "${SUITE}" \
  --qk_config_json "${QK_CONFIG}" \
  --num_trials_per_task "${NUM_TRIALS}" \
  --task_ids "${TASK_IDS}" \
  --summary_json_path "${RUN_DIR}/summary.json" \
  --use_wandb False \
  --run_id_note "${RUN_NAME}" \
  --local_log_dir "${RUN_DIR}/official_logs"

echo "[VLA-ADP] done suite=${SUITE} prune=${PRUNE_RATE} run=${RUN_NAME} $(date -Is)"
