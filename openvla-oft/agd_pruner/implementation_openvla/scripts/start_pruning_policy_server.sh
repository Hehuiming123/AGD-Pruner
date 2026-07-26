#!/usr/bin/env bash
set -euo pipefail

cd .

VERSION="${VERSION:-v1}"
SUITE="${SUITE:-libero_spatial}"
METHOD="${METHOD:-gate}"
PRUNE_RATE="${PRUNE_RATE:-0.7}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-18080}"
DTYPE="${DTYPE:-bf16}"
SELECTION_POLICY="${SELECTION_POLICY:-topk}"
ENABLE_SPATIAL="${ENABLE_SPATIAL:-0}"
ENABLE_TEMPORAL="${ENABLE_TEMPORAL:-0}"
ENABLE_SEMANTIC_ANCHOR="${ENABLE_SEMANTIC_ANCHOR:-0}"
ENABLE_MOTION_ANCHOR="${ENABLE_MOTION_ANCHOR:-0}"
ENABLE_GEOMETRIC_ANCHOR="${ENABLE_GEOMETRIC_ANCHOR:-0}"
SPATIAL_ALPHA="${SPATIAL_ALPHA:-0.8}"
LOCAL_WINDOW="${LOCAL_WINDOW:-3}"
SEED_RATIO="${SEED_RATIO:-0.7}"
EMA_BETA="${EMA_BETA:-0.7}"
PERSIST_RATIO="${PERSIST_RATIO:-0.1}"
SEMANTIC_ANCHOR_RATIO="${SEMANTIC_ANCHOR_RATIO:-0.0}"
MOTION_ANCHOR_RATIO="${MOTION_ANCHOR_RATIO:-0.0}"
GEOMETRIC_ANCHOR_RATIO="${GEOMETRIC_ANCHOR_RATIO:-0.0}"
SEMANTIC_IOU_THRESHOLD="${SEMANTIC_IOU_THRESHOLD:--1.0}"
CAUSAL_SEED_RATIO="${CAUSAL_SEED_RATIO:--1.0}"
VIEW_MIN_BUDGET_SHARE="${VIEW_MIN_BUDGET_SHARE:-0.35}"
VIEW_MAX_BUDGET_SHARE="${VIEW_MAX_BUDGET_SHARE:-0.65}"
ENABLE_REDUNDANCY="${ENABLE_REDUNDANCY:-0}"
ENABLE_VIEW_COMPLEMENT="${ENABLE_VIEW_COMPLEMENT:-0}"
ENABLE_CAUSAL_MEMORY="${ENABLE_CAUSAL_MEMORY:-0}"
CANDIDATE_RATIO="${CANDIDATE_RATIO:-2.0}"
REDUNDANCY_MODE="${REDUNDANCY_MODE:-greedy}"
LAMBDA_REDUNDANCY="${LAMBDA_REDUNDANCY:-0.10}"
DENSITY_TOP_R="${DENSITY_TOP_R:-8}"
SPATIAL_SIGMA="${SPATIAL_SIGMA:-0.10}"
LAMBDA_VIEW="${LAMBDA_VIEW:-0.05}"
LAMBDA_MEMORY="${LAMBDA_MEMORY:-0.10}"
MEMORY_DECAY="${MEMORY_DECAY:-0.80}"
MEMORY_NEIGHBOR_RADIUS="${MEMORY_NEIGHBOR_RADIUS:-0.08}"
MIN_TOKENS_PER_VIEW="${MIN_TOKENS_PER_VIEW:--1}"
MIN_VIEW_BUDGET_SHARE="${MIN_VIEW_BUDGET_SHARE:-0.20}"
CONDITIONAL_SPATIAL_THRESHOLD="${CONDITIONAL_SPATIAL_THRESHOLD:-0.35}"
CONDITIONAL_VIEW_LOW="${CONDITIONAL_VIEW_LOW:-0.25}"
CONDITIONAL_VIEW_HIGH="${CONDITIONAL_VIEW_HIGH:-0.75}"
GUARDED_FEATURE_SIMILARITY_THRESHOLD="${GUARDED_FEATURE_SIMILARITY_THRESHOLD:-0.35}"
GUARDED_TEMPORAL_IOU_THRESHOLD="${GUARDED_TEMPORAL_IOU_THRESHOLD:-0.55}"
GUARDED_BASE_BUDGET_POLICY="${GUARDED_BASE_BUDGET_POLICY:-per_camera}"
RISK_MODE="${RISK_MODE:-prune_rate}"
RISK_HEAD_CHECKPOINT="${RISK_HEAD_CHECKPOINT:-}"
SAFEGUARD_HEAD_CHECKPOINT="${SAFEGUARD_HEAD_CHECKPOINT:-}"
ENABLE_LEARNED_SAFEGUARD="${ENABLE_LEARNED_SAFEGUARD:-0}"
SAFEGUARD_MIN_WRIST_SHARE="${SAFEGUARD_MIN_WRIST_SHARE:-0.40}"
SAFEGUARD_MAX_WRIST_SHARE="${SAFEGUARD_MAX_WRIST_SHARE:-0.60}"
SAFEGUARD_MAX_REPAIR_RATIO="${SAFEGUARD_MAX_REPAIR_RATIO:-0.18}"
RISK_ACTIVE_THRESHOLD="${RISK_ACTIVE_THRESHOLD:-0.50}"
RISK_SCORE_MARGIN_THRESHOLD="${RISK_SCORE_MARGIN_THRESHOLD:-0.08}"
RISK_WEIGHT_CONCENTRATION="${RISK_WEIGHT_CONCENTRATION:-1.0}"
RISK_WEIGHT_VIEW="${RISK_WEIGHT_VIEW:-1.0}"
RISK_WEIGHT_SEMANTIC="${RISK_WEIGHT_SEMANTIC:-1.0}"
RISK_WEIGHT_UNCERTAINTY="${RISK_WEIGHT_UNCERTAINTY:-0.5}"
RISK_WEIGHT_SIMILARITY="${RISK_WEIGHT_SIMILARITY:-0.5}"
RISK_BIAS="${RISK_BIAS:--0.8}"
RISK_TEMPERATURE="${RISK_TEMPERATURE:-4.0}"
GUARDED_TAIL_REPAIR="${GUARDED_TAIL_REPAIR:-0}"
TAIL_SEED_RATIO_LOW="${TAIL_SEED_RATIO_LOW:-0.95}"
TAIL_SEED_RATIO_HIGH="${TAIL_SEED_RATIO_HIGH:-0.70}"
TAIL_MAX_REPLACE_LOW="${TAIL_MAX_REPLACE_LOW:-0.02}"
TAIL_MAX_REPLACE_HIGH="${TAIL_MAX_REPLACE_HIGH:-0.15}"
HYBRID_TAIL_REPAIR="${HYBRID_TAIL_REPAIR:-0}"
HYBRID_TAIL_SEED_RATIO_LOW="${HYBRID_TAIL_SEED_RATIO_LOW:-0.98}"
HYBRID_TAIL_SEED_RATIO_HIGH="${HYBRID_TAIL_SEED_RATIO_HIGH:-0.82}"
HYBRID_TAIL_MAX_REPLACE_LOW="${HYBRID_TAIL_MAX_REPLACE_LOW:-0.01}"
HYBRID_TAIL_MAX_REPLACE_HIGH="${HYBRID_TAIL_MAX_REPLACE_HIGH:-0.10}"
IAP_SEMANTIC_TOP_RATIO="${IAP_SEMANTIC_TOP_RATIO:-0.35}"
IAP_MOTION_TOP_RATIO="${IAP_MOTION_TOP_RATIO:-0.35}"
IAP_GEOMETRIC_TOP_RATIO="${IAP_GEOMETRIC_TOP_RATIO:-0.20}"
IAP_IOU_THRESHOLD="${IAP_IOU_THRESHOLD:-0.20}"
IAP_MOTION_DECAY="${IAP_MOTION_DECAY:-0.80}"
IAP_MIN_VIEW_SHARE="${IAP_MIN_VIEW_SHARE:-0.15}"
IAP_MAX_VIEW_SHARE="${IAP_MAX_VIEW_SHARE:-0.85}"
TF_TEMPORAL_GAMMA="${TF_TEMPORAL_GAMMA:-0.80}"
TF_SEMANTIC_WEIGHT="${TF_SEMANTIC_WEIGHT:-0.55}"
TF_ACTION_WEIGHT="${TF_ACTION_WEIGHT:-0.45}"
TF_FASTV_K="${TF_FASTV_K:-3}"
TF_VLA_PRUNER_LAYER="${TF_VLA_PRUNER_LAYER:-15}"
TF_AV_HIST_W="${TF_AV_HIST_W:-3}"
TF_LAMBDA_REDUNDANCY="${TF_LAMBDA_REDUNDANCY:-0.05}"
TF_CANDIDATE_RATIO="${TF_CANDIDATE_RATIO:-2.0}"
TF_STATIC_SIMILARITY_THRESHOLD="${TF_STATIC_SIMILARITY_THRESHOLD:-0.85}"
TF_TASK_TOP_RATIO="${TF_TASK_TOP_RATIO:-0.30}"
TF_DYNAMIC_WEIGHT="${TF_DYNAMIC_WEIGHT:-0.35}"
TF_GLOBAL_GAMMA="${TF_GLOBAL_GAMMA:-0.85}"
TF_GLOBAL_WEIGHT="${TF_GLOBAL_WEIGHT:-0.45}"
TF_LOCAL_WEIGHT="${TF_LOCAL_WEIGHT:-0.40}"
TF_GEOMETRY_WEIGHT="${TF_GEOMETRY_WEIGHT:-0.05}"
TF_SPEED_THRESHOLD="${TF_SPEED_THRESHOLD:-0.03}"
TF_SPEED_SCALE="${TF_SPEED_SCALE:-20.0}"
TF_MIN_VIEW_SHARE="${TF_MIN_VIEW_SHARE:-0.0}"
TF_MAX_VIEW_SHARE="${TF_MAX_VIEW_SHARE:-1.0}"
ENABLE_STRUCTURE_REPAIR="${ENABLE_STRUCTURE_REPAIR:-0}"
STRUCTURE_MIN_PRUNE_RATE="${STRUCTURE_MIN_PRUNE_RATE:-0.85}"
STRUCTURE_SEED_RATIO_LOW="${STRUCTURE_SEED_RATIO_LOW:-0.92}"
STRUCTURE_SEED_RATIO_HIGH="${STRUCTURE_SEED_RATIO_HIGH:-0.74}"
STRUCTURE_MAX_REPLACE_LOW="${STRUCTURE_MAX_REPLACE_LOW:-0.04}"
STRUCTURE_MAX_REPLACE_HIGH="${STRUCTURE_MAX_REPLACE_HIGH:-0.18}"
STRUCTURE_NEIGHBOR_RADIUS="${STRUCTURE_NEIGHBOR_RADIUS:-1}"
STRUCTURE_SEED_TOP_RATIO="${STRUCTURE_SEED_TOP_RATIO:-0.45}"
STRUCTURE_CONTEXT_WEIGHT="${STRUCTURE_CONTEXT_WEIGHT:-0.55}"
STRUCTURE_SCORE_WEIGHT="${STRUCTURE_SCORE_WEIGHT:-0.45}"
ENABLE_PHASE_CONFIDENCE_REPAIR="${ENABLE_PHASE_CONFIDENCE_REPAIR:-0}"
PHASE_MIN_PRUNE_RATE="${PHASE_MIN_PRUNE_RATE:-0.85}"
PHASE_CONF_LOW_THRESHOLD="${PHASE_CONF_LOW_THRESHOLD:-0.42}"
PHASE_CONF_HIGH_THRESHOLD="${PHASE_CONF_HIGH_THRESHOLD:-0.62}"
PHASE_DIVERSITY_GRID="${PHASE_DIVERSITY_GRID:-4}"
PHASE_CANDIDATE_POOL_RATIO="${PHASE_CANDIDATE_POOL_RATIO:-3.0}"
PHASE_DIVERSITY_REPLACE_LOW="${PHASE_DIVERSITY_REPLACE_LOW:-0.04}"
PHASE_DIVERSITY_REPLACE_HIGH="${PHASE_DIVERSITY_REPLACE_HIGH:-0.18}"
PHASE_WRIST_CAM_ID="${PHASE_WRIST_CAM_ID:--1}"
PHASE_WRIST_MIN_APPROACH="${PHASE_WRIST_MIN_APPROACH:-0.40}"
PHASE_WRIST_MIN_GRASP="${PHASE_WRIST_MIN_GRASP:-0.55}"
PHASE_WRIST_MIN_TRANSPORT="${PHASE_WRIST_MIN_TRANSPORT:-0.48}"
PHASE_WRIST_MIN_PLACE="${PHASE_WRIST_MIN_PLACE:-0.46}"
PHASE_WRIST_MAX="${PHASE_WRIST_MAX:-0.68}"
PHASE_PROGRESS_DENOMINATOR="${PHASE_PROGRESS_DENOMINATOR:-200.0}"
PHASE_GRIPPER_DELTA_THRESHOLD="${PHASE_GRIPPER_DELTA_THRESHOLD:-0.08}"
PHASE_EEF_SPEED_THRESHOLD="${PHASE_EEF_SPEED_THRESHOLD:-0.004}"

if [[ "${VERSION}" == "v2" ]]; then
  SUBDIR="v2_expert_residual"
else
  SUBDIR="v1_self_action"
fi

extra=()
if [[ -n "${PRETRAINED_CHECKPOINT:-}" ]]; then
  extra+=(--pretrained_checkpoint "${PRETRAINED_CHECKPOINT}")
fi
if [[ -n "${RISK_HEAD_CHECKPOINT:-}" ]]; then
  extra+=(--risk_head_checkpoint "${RISK_HEAD_CHECKPOINT}")
fi
if [[ -n "${SAFEGUARD_HEAD_CHECKPOINT:-}" ]]; then
  extra+=(--safeguard_head_checkpoint "${SAFEGUARD_HEAD_CHECKPOINT}")
fi
if [[ "${ENABLE_LEARNED_SAFEGUARD}" == "1" ]]; then
  extra+=(--enable_learned_safeguard)
fi
if [[ "${METHOD}" == "gate" ]]; then
  if [[ -z "${GATE_CHECKPOINT:-}" ]]; then
    echo "GATE_CHECKPOINT is required for METHOD=gate" >&2
    exit 2
  fi
  extra+=(--gate_checkpoint "${GATE_CHECKPOINT}")
fi
if [[ "${ENABLE_SPATIAL}" == "1" ]]; then
  extra+=(--enable_spatial)
fi
if [[ "${ENABLE_TEMPORAL}" == "1" ]]; then
  extra+=(--enable_temporal)
fi
if [[ "${ENABLE_SEMANTIC_ANCHOR}" == "1" ]]; then
  extra+=(--enable_semantic_anchor)
fi
if [[ "${ENABLE_MOTION_ANCHOR}" == "1" ]]; then
  extra+=(--enable_motion_anchor)
fi
if [[ "${ENABLE_GEOMETRIC_ANCHOR}" == "1" ]]; then
  extra+=(--enable_geometric_anchor)
fi
if [[ "${ENABLE_REDUNDANCY}" == "1" ]]; then
  extra+=(--enable_redundancy)
fi
if [[ "${ENABLE_VIEW_COMPLEMENT}" == "1" ]]; then
  extra+=(--enable_view_complement)
fi
if [[ "${ENABLE_CAUSAL_MEMORY}" == "1" ]]; then
  extra+=(--enable_causal_memory)
fi
if [[ "${RISK_SCALE_BY_PRUNE:-0}" == "1" ]]; then
  extra+=(--risk_scale_by_prune)
fi
if [[ "${GUARDED_TAIL_REPAIR}" == "1" ]]; then
  extra+=(--guarded_tail_repair)
fi
if [[ "${HYBRID_TAIL_REPAIR}" == "1" ]]; then
  extra+=(--hybrid_tail_repair)
fi
if [[ "${ENABLE_STRUCTURE_REPAIR}" == "1" ]]; then
  extra+=(--enable_structure_repair)
fi
if [[ "${ENABLE_PHASE_CONFIDENCE_REPAIR}" == "1" ]]; then
  extra+=(--enable_phase_confidence_repair)
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" python "causal_pruning/${SUBDIR}/server_pruning_policy.py" \
  --suite "${SUITE}" \
  --method "${METHOD}" \
  --prune_rate "${PRUNE_RATE}" \
  --port "${PORT}" \
  --dtype "${DTYPE}" \
  --selection_policy "${SELECTION_POLICY}" \
  --spatial_alpha "${SPATIAL_ALPHA}" \
  --local_window "${LOCAL_WINDOW}" \
  --seed_ratio "${SEED_RATIO}" \
  --ema_beta "${EMA_BETA}" \
  --persist_ratio "${PERSIST_RATIO}" \
  --semantic_anchor_ratio "${SEMANTIC_ANCHOR_RATIO}" \
  --motion_anchor_ratio "${MOTION_ANCHOR_RATIO}" \
  --geometric_anchor_ratio "${GEOMETRIC_ANCHOR_RATIO}" \
  --semantic_iou_threshold "${SEMANTIC_IOU_THRESHOLD}" \
  --causal_seed_ratio "${CAUSAL_SEED_RATIO}" \
  --view_min_budget_share "${VIEW_MIN_BUDGET_SHARE}" \
  --view_max_budget_share "${VIEW_MAX_BUDGET_SHARE}" \
  --candidate_ratio "${CANDIDATE_RATIO}" \
  --redundancy_mode "${REDUNDANCY_MODE}" \
  --lambda_redundancy "${LAMBDA_REDUNDANCY}" \
  --density_top_r "${DENSITY_TOP_R}" \
  --spatial_sigma "${SPATIAL_SIGMA}" \
  --lambda_view "${LAMBDA_VIEW}" \
  --lambda_memory "${LAMBDA_MEMORY}" \
  --memory_decay "${MEMORY_DECAY}" \
  --memory_neighbor_radius "${MEMORY_NEIGHBOR_RADIUS}" \
  --min_tokens_per_view "${MIN_TOKENS_PER_VIEW}" \
  --min_view_budget_share "${MIN_VIEW_BUDGET_SHARE}" \
  --conditional_spatial_threshold "${CONDITIONAL_SPATIAL_THRESHOLD}" \
  --conditional_view_low "${CONDITIONAL_VIEW_LOW}" \
  --conditional_view_high "${CONDITIONAL_VIEW_HIGH}" \
  --conditional_min_prune_for_safeguard "${CONDITIONAL_MIN_PRUNE_FOR_SAFEGUARD:-0.50}" \
  --conditional_min_prune_for_semantic "${CONDITIONAL_MIN_PRUNE_FOR_SEMANTIC:-0.90}" \
  --guarded_feature_similarity_threshold "${GUARDED_FEATURE_SIMILARITY_THRESHOLD}" \
  --guarded_temporal_iou_threshold "${GUARDED_TEMPORAL_IOU_THRESHOLD}" \
  --guarded_base_budget_policy "${GUARDED_BASE_BUDGET_POLICY}" \
  --risk_mode "${RISK_MODE}" \
  --risk_active_threshold "${RISK_ACTIVE_THRESHOLD}" \
  --risk_score_margin_threshold "${RISK_SCORE_MARGIN_THRESHOLD}" \
  --risk_weight_concentration "${RISK_WEIGHT_CONCENTRATION}" \
  --risk_weight_view "${RISK_WEIGHT_VIEW}" \
  --risk_weight_semantic "${RISK_WEIGHT_SEMANTIC}" \
  --risk_weight_uncertainty "${RISK_WEIGHT_UNCERTAINTY}" \
  --risk_weight_similarity "${RISK_WEIGHT_SIMILARITY}" \
  --risk_bias "${RISK_BIAS}" \
  --risk_temperature "${RISK_TEMPERATURE}" \
  --risk_prune_reference "${RISK_PRUNE_REFERENCE:-0.70}" \
  --risk_prune_power "${RISK_PRUNE_POWER:-2.0}" \
  --risk_module_active_threshold "${RISK_MODULE_ACTIVE_THRESHOLD:-0.20}" \
  --safeguard_min_wrist_share "${SAFEGUARD_MIN_WRIST_SHARE}" \
  --safeguard_max_wrist_share "${SAFEGUARD_MAX_WRIST_SHARE}" \
  --safeguard_max_repair_ratio "${SAFEGUARD_MAX_REPAIR_RATIO}" \
  --tail_seed_ratio_low "${TAIL_SEED_RATIO_LOW}" \
  --tail_seed_ratio_high "${TAIL_SEED_RATIO_HIGH}" \
  --tail_max_replace_low "${TAIL_MAX_REPLACE_LOW}" \
  --tail_max_replace_high "${TAIL_MAX_REPLACE_HIGH}" \
  --hybrid_tail_seed_ratio_low "${HYBRID_TAIL_SEED_RATIO_LOW}" \
  --hybrid_tail_seed_ratio_high "${HYBRID_TAIL_SEED_RATIO_HIGH}" \
  --hybrid_tail_max_replace_low "${HYBRID_TAIL_MAX_REPLACE_LOW}" \
  --hybrid_tail_max_replace_high "${HYBRID_TAIL_MAX_REPLACE_HIGH}" \
  --iap_semantic_top_ratio "${IAP_SEMANTIC_TOP_RATIO}" \
  --iap_motion_top_ratio "${IAP_MOTION_TOP_RATIO}" \
  --iap_geometric_top_ratio "${IAP_GEOMETRIC_TOP_RATIO}" \
  --iap_iou_threshold "${IAP_IOU_THRESHOLD}" \
  --iap_motion_decay "${IAP_MOTION_DECAY}" \
  --iap_min_view_share "${IAP_MIN_VIEW_SHARE}" \
  --iap_max_view_share "${IAP_MAX_VIEW_SHARE}" \
  --tf_temporal_gamma "${TF_TEMPORAL_GAMMA}" \
  --tf_semantic_weight "${TF_SEMANTIC_WEIGHT}" \
  --tf_action_weight "${TF_ACTION_WEIGHT}" \
  --tf_fastv_k "${TF_FASTV_K}" \
  --tf_vla_pruner_layer "${TF_VLA_PRUNER_LAYER}" \
  --tf_av_hist_w "${TF_AV_HIST_W}" \
  --tf_lambda_redundancy "${TF_LAMBDA_REDUNDANCY}" \
  --tf_candidate_ratio "${TF_CANDIDATE_RATIO}" \
  --tf_static_similarity_threshold "${TF_STATIC_SIMILARITY_THRESHOLD}" \
  --tf_task_top_ratio "${TF_TASK_TOP_RATIO}" \
  --tf_dynamic_weight "${TF_DYNAMIC_WEIGHT}" \
  --tf_global_gamma "${TF_GLOBAL_GAMMA}" \
  --tf_global_weight "${TF_GLOBAL_WEIGHT}" \
  --tf_local_weight "${TF_LOCAL_WEIGHT}" \
  --tf_geometry_weight "${TF_GEOMETRY_WEIGHT}" \
  --tf_speed_threshold "${TF_SPEED_THRESHOLD}" \
  --tf_speed_scale "${TF_SPEED_SCALE}" \
  --tf_min_view_share "${TF_MIN_VIEW_SHARE}" \
  --tf_max_view_share "${TF_MAX_VIEW_SHARE}" \
  --structure_min_prune_rate "${STRUCTURE_MIN_PRUNE_RATE}" \
  --structure_seed_ratio_low "${STRUCTURE_SEED_RATIO_LOW}" \
  --structure_seed_ratio_high "${STRUCTURE_SEED_RATIO_HIGH}" \
  --structure_max_replace_low "${STRUCTURE_MAX_REPLACE_LOW}" \
  --structure_max_replace_high "${STRUCTURE_MAX_REPLACE_HIGH}" \
  --structure_neighbor_radius "${STRUCTURE_NEIGHBOR_RADIUS}" \
  --structure_seed_top_ratio "${STRUCTURE_SEED_TOP_RATIO}" \
  --structure_context_weight "${STRUCTURE_CONTEXT_WEIGHT}" \
  --structure_score_weight "${STRUCTURE_SCORE_WEIGHT}" \
  --phase_min_prune_rate "${PHASE_MIN_PRUNE_RATE}" \
  --phase_conf_low_threshold "${PHASE_CONF_LOW_THRESHOLD}" \
  --phase_conf_high_threshold "${PHASE_CONF_HIGH_THRESHOLD}" \
  --phase_diversity_grid "${PHASE_DIVERSITY_GRID}" \
  --phase_candidate_pool_ratio "${PHASE_CANDIDATE_POOL_RATIO}" \
  --phase_diversity_replace_low "${PHASE_DIVERSITY_REPLACE_LOW}" \
  --phase_diversity_replace_high "${PHASE_DIVERSITY_REPLACE_HIGH}" \
  --phase_wrist_cam_id "${PHASE_WRIST_CAM_ID}" \
  --phase_wrist_min_approach "${PHASE_WRIST_MIN_APPROACH}" \
  --phase_wrist_min_grasp "${PHASE_WRIST_MIN_GRASP}" \
  --phase_wrist_min_transport "${PHASE_WRIST_MIN_TRANSPORT}" \
  --phase_wrist_min_place "${PHASE_WRIST_MIN_PLACE}" \
  --phase_wrist_max "${PHASE_WRIST_MAX}" \
  --phase_progress_denominator "${PHASE_PROGRESS_DENOMINATOR}" \
  --phase_gripper_delta_threshold "${PHASE_GRIPPER_DELTA_THRESHOLD}" \
  --phase_eef_speed_threshold "${PHASE_EEF_SPEED_THRESHOLD}" \
  "${extra[@]}"
