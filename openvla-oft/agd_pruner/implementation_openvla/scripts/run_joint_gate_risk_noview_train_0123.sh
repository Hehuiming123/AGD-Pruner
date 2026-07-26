#!/usr/bin/env bash
set -euo pipefail

# Joint Gate + RiskHead training without view-allocation target.
#
# This is the "true joint" version to run later on GPUs 0-3:
#   - Gate is trained by ranking + subset BCE, so redundancy-aware subset
#     supervision can directly shape Gate logits.
#   - RiskHead is trained in the same pass, but its view target is disabled.
#   - Cross-view budget is delegated to gate_view at inference time.
#   - RiskHead only learns intra-view redundancy / semantic safeguard strength.
#
# By default this script also launches clean 0-3 online evaluation after
# selecting the best joint checkpoint.  Set RUN_ONLINE_AFTER=0 to train only.

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export GATE_TORCH_NUM_THREADS="${GATE_TORCH_NUM_THREADS:-6}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
CACHE_DIR="${CACHE_DIR:-outputs/causal_pruning_v3_mixed_action_causal_set_cache_cr2_lam005_keep0970503010}"
OUT_ROOT="${OUT_ROOT:-outputs/joint_gate_risk_noview_${STAMP}}"
RUN_ONLINE_AFTER="${RUN_ONLINE_AFTER:-1}"
ONLINE_EVAL_ROOT="${ONLINE_EVAL_ROOT:-outputs/joint_gate_risk_noview_eval_${STAMP}}"
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5}"
GATE_BATCH_SIZE="${GATE_BATCH_SIZE:-64}"
GATE_MAX_VAL_SAMPLES="${GATE_MAX_VAL_SAMPLES:-8192}"
mkdir -p "${OUT_ROOT}/logs" "${OUT_ROOT}/sweep"
echo $$ > "${OUT_ROOT}/pipeline.pid"
exec > >(tee -a "${OUT_ROOT}/pipeline.log") 2>&1

echo "[JOINT_NOVIEW] $(date -Is) start"
echo "[JOINT_NOVIEW] CACHE_DIR=${CACHE_DIR}"
echo "[JOINT_NOVIEW] OUT_ROOT=${OUT_ROOT}"
echo "[JOINT_NOVIEW] RUN_ONLINE_AFTER=${RUN_ONLINE_AFTER}"
echo "[JOINT_NOVIEW] PRUNE_RATES=${PRUNE_RATES}"
echo "[JOINT_NOVIEW] GATE_BATCH_SIZE=${GATE_BATCH_SIZE}"
echo "[JOINT_NOVIEW] GATE_MAX_VAL_SAMPLES=${GATE_MAX_VAL_SAMPLES}"

if [[ ! -d "${CACHE_DIR}" ]]; then
  echo "[JOINT_NOVIEW][ERROR] missing CACHE_DIR=${CACHE_DIR}" >&2
  exit 2
fi

train_one() {
  local name="$1"
  local gpu="$2"
  local lr="$3"
  local subset_w="$4"
  local risk_w="$5"
  local epochs="$6"
  local pairs="$7"
  echo "[JOINT_NOVIEW] train ${name} gpu=${gpu} lr=${lr} subset=${subset_w} risk=${risk_w} epochs=${epochs} pairs=${pairs}"
  CUDA_VISIBLE_DEVICES="${gpu}" python causal_pruning/common/train_gate_streaming.py \
    --cache_dir "${CACHE_DIR}" \
    --output_dir "${OUT_ROOT}/sweep" \
    --run_name "${name}" \
    --epochs "${epochs}" \
    --batch_size "${GATE_BATCH_SIZE}" \
    --lr "${lr}" \
    --hidden_dim 512 \
    --dropout 0.10 \
    --dist_weight 0.0 \
    --subset_weight "${subset_w}" \
    --train_risk_head \
    --risk_weight "${risk_w}" \
    --risk_hidden_dim 64 \
    --risk_dropout 0.05 \
    --risk_view_target_weight 0.0 \
    --risk_semantic_target_weight 1.0 \
    --pairs_per_camera "${pairs}" \
    --rank_margin 0.05 \
    --rank_strategy all_rank_pairwise \
    --rank_scope global \
    --keep_ratios "0.9,0.7,0.5,0.3,0.1" \
    --keep_weights "0.08,0.12,0.20,0.28,0.32" \
    --max_val_samples "${GATE_MAX_VAL_SAMPLES}" \
    --log_every 20 \
    --save_every_epoch \
    > "${OUT_ROOT}/logs/train_${name}.log" 2>&1
  echo "[JOINT_NOVIEW] train done ${name}"
}

train_one "joint_noview_A_sw010_rw003_lr3e4_e18_p1536" 0 "3e-4" "0.10" "0.03" 18 1536 &
pids=("$!")
train_one "joint_noview_B_sw020_rw003_lr3e4_e18_p1536" 1 "3e-4" "0.20" "0.03" 18 1536 &
pids+=("$!")
train_one "joint_noview_C_sw020_rw005_lr1e4_e22_p1536" 2 "1e-4" "0.20" "0.05" 22 1536 &
pids+=("$!")
train_one "joint_noview_D_sw030_rw005_lr1e4_e22_p2048" 3 "1e-4" "0.30" "0.05" 22 2048 &
pids+=("$!")

fail=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    fail=1
  fi
done
if [[ "${fail}" != "0" ]]; then
  echo "[JOINT_NOVIEW][ERROR] at least one joint training failed" >&2
  exit 3
fi

python - <<'PY' "${OUT_ROOT}"
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = []
for f in sorted((root / "sweep").glob("*/epoch_metrics.jsonl")):
    best = None
    for line in f.read_text().splitlines():
        try:
            row = json.loads(line)
        except Exception:
            continue
        if row.get("type") != "epoch":
            continue
        score = float(row.get("overlap_mean", -1.0))
        if best is None or score > best[0]:
            best = (score, row)
    if best:
        run = f.parent
        rows.append((best[0], run.name, str(run / "best.pt"), str(run / "best_risk.pt"), best[1]))
rows.sort(reverse=True, key=lambda x: x[0])
(root / "joint_selection_summary.json").write_text(json.dumps({
    "selected": {
        "name": rows[0][1],
        "overlap_mean": rows[0][0],
        "gate_checkpoint": rows[0][2],
        "risk_head_checkpoint": rows[0][3],
        "metrics": rows[0][4],
    } if rows else None,
    "all": [
        {"name": n, "overlap_mean": s, "gate_checkpoint": g, "risk_head_checkpoint": r, "metrics": m}
        for s, n, g, r, m in rows
    ],
}, ensure_ascii=False, indent=2) + "\\n")
if rows:
    (root / "selected_gate.txt").write_text(rows[0][2] + "\n")
    (root / "selected_risk_head.txt").write_text(rows[0][3] + "\n")
    print("[JOINT_NOVIEW] selected", rows[0][1], rows[0][0], rows[0][2], rows[0][3])
else:
    raise SystemExit("no joint runs found")
PY

if [[ "${RUN_ONLINE_AFTER}" == "1" ]]; then
  SELECTED_GATE="$(cat "${OUT_ROOT}/selected_gate.txt")"
  SELECTED_RISK="$(cat "${OUT_ROOT}/selected_risk_head.txt")"
  SINGLE_RISK_HEAD="${SINGLE_RISK_HEAD:-$(cat outputs/riskhead_noview_gateview_abc_4567_20260612_063023/selected_risk_head_recovered.txt 2>/dev/null || true)}"
  SINGLE_RISK_GATE="${SINGLE_RISK_GATE:-outputs/causal_pruning_v3mix_pure20_conservative_evidence/gate_sweep/v3mix_pure20_B_allrank_lr5e5_p1024/best.pt}"
  echo "[JOINT_NOVIEW] launching 0-3 online eval: joint C-only first"
  echo "[JOINT_NOVIEW] SELECTED_GATE=${SELECTED_GATE}"
  echo "[JOINT_NOVIEW] SELECTED_RISK=${SELECTED_RISK}"
  GATE_CHECKPOINT="${SELECTED_GATE}" \
  RISK_HEAD_CHECKPOINT="${SELECTED_RISK}" \
  PRUNE_RATES="${PRUNE_RATES}" \
  EVAL_ROOT="${ONLINE_EVAL_ROOT}" \
  PIPELINE_DIR="${OUT_ROOT}/online_joint_c_only" \
  GPU_IDS="0 1 2 3" \
  PORTS="20940 20941 20942 20943" \
  RUN_PREFIX="joint_gate_risk_C_intraview" \
  bash causal_pruning/scripts/run_gate_view_riskhead_c_only_4gpu.sh

  if [[ -n "${SINGLE_RISK_HEAD}" && -f "${SINGLE_RISK_HEAD}" && -f "${SINGLE_RISK_GATE}" ]]; then
    echo "[JOINT_NOVIEW] launching 0-3 online eval: single-trained RiskHead C-only"
    echo "[JOINT_NOVIEW] SINGLE_RISK_GATE=${SINGLE_RISK_GATE}"
    echo "[JOINT_NOVIEW] SINGLE_RISK_HEAD=${SINGLE_RISK_HEAD}"
    GATE_CHECKPOINT="${SINGLE_RISK_GATE}" \
    RISK_HEAD_CHECKPOINT="${SINGLE_RISK_HEAD}" \
    PRUNE_RATES="${PRUNE_RATES}" \
    EVAL_ROOT="${ONLINE_EVAL_ROOT}" \
    PIPELINE_DIR="${OUT_ROOT}/online_single_risk_c_only" \
    GPU_IDS="0 1 2 3" \
    PORTS="20940 20941 20942 20943" \
    RUN_PREFIX="single_riskhead_C_intraview" \
    bash causal_pruning/scripts/run_gate_view_riskhead_c_only_4gpu.sh
  else
    echo "[JOINT_NOVIEW][WARN] skip single-trained RiskHead C-only: missing SINGLE_RISK_GATE or SINGLE_RISK_HEAD"
  fi
fi

echo "[JOINT_NOVIEW] $(date -Is) ALL DONE"
