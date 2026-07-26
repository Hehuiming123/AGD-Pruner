#!/usr/bin/env bash
set -euo pipefail

# Run FastV / VLA-Pruner / VLA-Cache through the add-oft implementation rather
# than the local pre-LLM HTTP pruning server.

ROOT=".."
OFFICIAL_ROOT="${OFFICIAL_ROOT:-${ROOT}/VLA-Pruner-add-oft/src/openvla-oft}"
DEPS_ROOT="${DEPS_ROOT:-${ROOT}/.deps/vla_pruner_official_min}"

source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${DEPS_ROOT}:${OFFICIAL_ROOT}/transformers/src:${OFFICIAL_ROOT}:${PYTHONPATH:-}"

METHOD_KEY="${METHOD_KEY:?METHOD_KEY is required: fastv|vla_pruner|vla_cache}"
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

FASTV_K="${FASTV_K:-3}"
FASTV_ATTENTION_SOURCE="${FASTV_ATTENTION_SOURCE:-prefill}"
VLA_PRUNER_LAYER="${VLA_PRUNER_LAYER:-15}"
VLA_PRUNER_MODE="${VLA_PRUNER_MODE:-semantic_action}"
VLA_PRUNER_SEMANTIC_WEIGHT="${VLA_PRUNER_SEMANTIC_WEIGHT:-0.5}"
VLA_PRUNER_ACTION_WEIGHT="${VLA_PRUNER_ACTION_WEIGHT:-0.5}"
VLA_PRUNER_AV_HIST_W="${VLA_PRUNER_AV_HIST_W:-3}"
VLA_PRUNER_AV_DECAY="${VLA_PRUNER_AV_DECAY:-0.8}"
VLA_PRUNER_ACTION_HORIZON="${VLA_PRUNER_ACTION_HORIZON:-0}"

case "${SUITE}" in
  libero_spatial) CKPT="${LIBERO_SPATIAL_CKPT:-checkpoints/openvla_oft/libero_spatial}" ;;
  libero_object) CKPT="${LIBERO_OBJECT_CKPT:-checkpoints/openvla_oft/libero_object}" ;;
  libero_goal) CKPT="${LIBERO_GOAL_CKPT:-checkpoints/openvla_oft/libero_goal}" ;;
  libero_10) CKPT="${LIBERO_10_CKPT:-checkpoints/openvla_oft/libero_10}" ;;
  *) echo "[ADD-OFT][ERROR] unknown suite: ${SUITE}" >&2; exit 2 ;;
esac

if [[ ! -d "${OFFICIAL_ROOT}" ]]; then
  echo "[ADD-OFT][ERROR] missing OFFICIAL_ROOT=${OFFICIAL_ROOT}" >&2
  exit 2
fi
if [[ ! -e "${CKPT}" ]]; then
  echo "[ADD-OFT][ERROR] missing checkpoint for ${SUITE}: ${CKPT}" >&2
  exit 2
fi

RUN_DIR="${OUTPUT_DIR}/${RUN_NAME}"
mkdir -p "${RUN_DIR}"

LOCK_ROOT="${LOCK_ROOT:-/tmp/openvla_add_oft_locks}"
mkdir -p "${LOCK_ROOT}"

repair_checkpoint_config_if_needed() {
  local ckpt="$1"
  python - "$ckpt" <<'PY'
import json
import shutil
import sys
from pathlib import Path

ckpt = Path(sys.argv[1])
config = ckpt / "config.json"
try:
    json.loads(config.read_text(encoding="utf-8"))
    print(f"[ADD-OFT] config json ok: {config}", flush=True)
    raise SystemExit(0)
except Exception as exc:
    print(f"[ADD-OFT][WARN] config json invalid: {config}: {exc}", flush=True)

valid_backups = []
for path in sorted(ckpt.glob("config.json.back*"), reverse=True):
    try:
        json.loads(path.read_text(encoding="utf-8"))
        valid_backups.append(path)
    except Exception:
        continue

if not valid_backups:
    raise SystemExit(f"[ADD-OFT][ERROR] no valid config backup found for {config}")

src = valid_backups[0]
broken = ckpt / f"config.json.broken.{__import__('time').strftime('%Y%m%d_%H%M%S')}"
shutil.copy2(config, broken)
shutil.copy2(src, config)
json.loads(config.read_text(encoding="utf-8"))
print(f"[ADD-OFT] restored valid config from {src} (broken saved to {broken})", flush=True)
PY
}

use_vla_cache=False
use_fastv=False
use_vla_pruner=False
case "${METHOD_KEY}" in
  fastv)
    use_vla_cache=False
    use_fastv=True
    use_vla_pruner=False
    ;;
  vla_pruner)
    use_vla_cache=False
    use_fastv=False
    use_vla_pruner=True
    ;;
  vla_cache)
    # VLA-Cache is not parameterized by a token pruning ratio in the original
    # implementation.  We still run it under each requested label so the table
    # has the same four prune-rate rows, but fastv_r is intentionally ignored.
    use_vla_cache=True
    use_fastv=False
    use_vla_pruner=False
    ;;
  *)
    echo "[ADD-OFT][ERROR] unknown METHOD_KEY=${METHOD_KEY}" >&2
    exit 2
    ;;
esac

cd "${OFFICIAL_ROOT}"
echo "[ADD-OFT] start method=${METHOD_KEY} suite=${SUITE} prune=${PRUNE_RATE} gpu=${GPU_ID} run=${RUN_NAME} $(date -Is)"
lock_key="$(echo "${CKPT}" | tr '/ ' '__')"
lock_file="${LOCK_ROOT}/${lock_key}.lock"
echo "[ADD-OFT] waiting lock ${lock_file}"
(
  flock -x 200
  echo "[ADD-OFT] acquired lock ${lock_file} $(date -Is)"
  repair_checkpoint_config_if_needed "${CKPT}"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" python experiments/robot/libero/run_libero_eval.py \
    --pretrained_checkpoint "${CKPT}" \
    --task_suite_name "${SUITE}" \
    --task_ids "${TASK_IDS}" \
    --num_trials_per_task "${NUM_TRIALS}" \
    --use_vla_cache "${use_vla_cache}" \
    --use_fastv "${use_fastv}" \
    --use_vla_pruner "${use_vla_pruner}" \
    --fastv_k "${FASTV_K}" \
    --fastv_r "${PRUNE_RATE}" \
    --fastv_attention_source "${FASTV_ATTENTION_SOURCE}" \
    --vla_pruner_layer "${VLA_PRUNER_LAYER}" \
    --vla_pruner_mode "${VLA_PRUNER_MODE}" \
    --vla_pruner_semantic_weight "${VLA_PRUNER_SEMANTIC_WEIGHT}" \
    --vla_pruner_action_weight "${VLA_PRUNER_ACTION_WEIGHT}" \
    --vla_pruner_av_hist_w "${VLA_PRUNER_AV_HIST_W}" \
    --vla_pruner_av_decay "${VLA_PRUNER_AV_DECAY}" \
    --vla_pruner_action_horizon "${VLA_PRUNER_ACTION_HORIZON}" \
    --save_rollout_videos False \
    --use_wandb False \
    --run_id_note "${RUN_NAME}" \
    --local_log_dir "${RUN_DIR}/official_logs" \
    --summary_json_path "${RUN_DIR}/summary.json"
  echo "[ADD-OFT] releasing lock ${lock_file} $(date -Is)"
) 200>"${lock_file}"

echo "[ADD-OFT] done method=${METHOD_KEY} suite=${SUITE} prune=${PRUNE_RATE} run=${RUN_NAME} $(date -Is)"
