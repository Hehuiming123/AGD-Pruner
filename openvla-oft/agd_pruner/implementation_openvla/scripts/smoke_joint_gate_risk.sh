#!/usr/bin/env bash
set -euo pipefail

# Minimal closed-loop check for the one-training Gate + RiskHead design.
#
# It verifies:
#   1. joint Gate/RiskHead training can run and save best.pt + best_risk.pt;
#   2. learned-risk guarded selector can load both checkpoints;
#   3. offline oracle MSE can execute real pre-LLM token deletion.
#
# 中文说明：
# 这是最小闭环检查脚本，不是正式实验。它只训练少量样本、只跑少量
# offline states，用来确认代码接口、权重保存、RiskHead 加载和 guarded
# selector 都是通的。

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

GPU="${GPU:-0}"
RUN_NAME="${RUN_NAME:-smoke_joint_gate_risk}"
CACHE_DIR="${CACHE_DIR:-outputs/causal_pruning_v3_mixed_action_causal_set_cache_cr2_lam005_keep0970503010}"
LABEL_DIR="${LABEL_DIR:-outputs/causal_pruning_v3_mixed_self_residual_labels}"
OUT_ROOT="${OUT_ROOT:-outputs/causal_pruning_v3_mixed_joint_gate_risk}"
TRAIN_OUT="${OUT_ROOT}/${RUN_NAME}"
OFFLINE_OUT="${OUT_ROOT}/${RUN_NAME}_offline"

rm -rf "${TRAIN_OUT}" "${OFFLINE_OUT}"

CUDA_VISIBLE_DEVICES="${GPU}" python causal_pruning/v1_self_action/train_gate_streaming.py \
  --cache_dir "${CACHE_DIR}" \
  --output_dir "${OUT_ROOT}" \
  --run_name "${RUN_NAME}" \
  --epochs 1 \
  --batch_size 16 \
  --lr 3e-4 \
  --weight_decay 1e-4 \
  --warmup_ratio 0.04 \
  --hidden_dim 128 \
  --dropout 0.1 \
  --dist_weight 0.0 \
  --subset_weight 0.2 \
  --train_risk_head \
  --risk_weight 0.05 \
  --risk_hidden_dim 32 \
  --risk_dropout 0.05 \
  --pairs_per_camera 128 \
  --rank_margin 0.05 \
  --rank_strategy all_rank_pairwise \
  --rank_scope global \
  --keep_ratios 0.9,0.7,0.5,0.3,0.1 \
  --keep_weights 0.10,0.15,0.20,0.25,0.30 \
  --rank_temperature 0.2 \
  --gap_weight 1.0 \
  --log_every 2 \
  --max_train_samples 128 \
  --max_val_samples 64 \
  --save_every_epoch

test -f "${TRAIN_OUT}/best.pt"
test -f "${TRAIN_OUT}/best_risk.pt"

CUDA_VISIBLE_DEVICES="${GPU}" python causal_pruning/v1_self_action/eval_oracle_mse.py \
  --label_dir "${LABEL_DIR}" \
  --suites libero_spatial \
  --num_states 2 \
  --keep_ratios 0.5 0.1 \
  --methods gate gate_guarded \
  --gate_checkpoint "${TRAIN_OUT}/best.pt" \
  --risk_head_checkpoint "${TRAIN_OUT}/best_risk.pt" \
  --risk_mode learned \
  --conditional_min_prune_for_safeguard 0.0 \
  --conditional_min_prune_for_semantic 0.0 \
  --output_dir "${OFFLINE_OUT}"

echo "[SMOKE] OK"
echo "[SMOKE] gate=${TRAIN_OUT}/best.pt"
echo "[SMOKE] risk=${TRAIN_OUT}/best_risk.pt"
echo "[SMOKE] offline=${OFFLINE_OUT}/oracle_summary.json"
