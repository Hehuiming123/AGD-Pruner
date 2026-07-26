#!/usr/bin/env bash
set -euo pipefail

# Safety watcher for the already-running joint no-view training job.
# It enforces the intended post-training order:
#   1) joint-trained Gate + joint-trained RiskHead C-only online eval
#   2) existing single-trained RiskHead C-only online eval
#
# This exists because an already-running bash script may have been started from
# an older version that launched ABC.  Once selected checkpoints appear, this
# watcher terminates that parent/eval group and launches the intended sequence.

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1

OUT_ROOT="${OUT_ROOT:-outputs/joint_gate_risk_noview_20260612_075832}"
ONLINE_EVAL_ROOT="${ONLINE_EVAL_ROOT:-outputs/joint_gate_risk_noview_eval_20260612_075832}"
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5}"
SINGLE_RISK_GATE="${SINGLE_RISK_GATE:-outputs/causal_pruning_v3mix_pure20_conservative_evidence/gate_sweep/v3mix_pure20_B_allrank_lr5e5_p1024/best.pt}"
SINGLE_RISK_HEAD="${SINGLE_RISK_HEAD:-$(cat outputs/riskhead_noview_gateview_abc_4567_20260612_063023/selected_risk_head_recovered.txt 2>/dev/null || true)}"
PARENT_PGID="${PARENT_PGID:-1818018}"

LOG="${OUT_ROOT}/watch_c_only_override.log"
mkdir -p "${OUT_ROOT}"
echo $$ > "${OUT_ROOT}/watch_c_only_override.pid"
exec > >(tee -a "${LOG}") 2>&1

echo "[WATCH_C_ONLY] $(date -Is) start"
echo "[WATCH_C_ONLY] OUT_ROOT=${OUT_ROOT}"
echo "[WATCH_C_ONLY] ONLINE_EVAL_ROOT=${ONLINE_EVAL_ROOT}"
echo "[WATCH_C_ONLY] PRUNE_RATES=${PRUNE_RATES}"
echo "[WATCH_C_ONLY] PARENT_PGID=${PARENT_PGID}"
echo "[WATCH_C_ONLY] SINGLE_RISK_GATE=${SINGLE_RISK_GATE}"
echo "[WATCH_C_ONLY] SINGLE_RISK_HEAD=${SINGLE_RISK_HEAD}"

while [[ ! -f "${OUT_ROOT}/selected_gate.txt" || ! -f "${OUT_ROOT}/selected_risk_head.txt" ]]; do
  echo "[WATCH_C_ONLY] waiting selected checkpoints $(date -Is)"
  sleep 60
done

SELECTED_GATE="$(cat "${OUT_ROOT}/selected_gate.txt")"
SELECTED_RISK="$(cat "${OUT_ROOT}/selected_risk_head.txt")"
echo "[WATCH_C_ONLY] selected joint gate=${SELECTED_GATE}"
echo "[WATCH_C_ONLY] selected joint risk=${SELECTED_RISK}"

# Stop the old parent group after training has produced selected checkpoints.
# It is safe now; training is done.  This prevents the older ABC post-step from
# occupying GPUs 0-3 before the intended C-only sequence.
if [[ -n "${PARENT_PGID}" ]]; then
  echo "[WATCH_C_ONLY] stopping old parent PGID=${PARENT_PGID} if alive"
  kill -TERM "-${PARENT_PGID}" 2>/dev/null || true
  sleep 10
fi

# Clean any accidentally-started 0-3 online eval that uses ports 20940-20943.
pkill -TERM -f 'server_pruning_policy.py .*--port 2094[0-3]' 2>/dev/null || true
pkill -TERM -f 'eval_libero_http.py .*127.0.0.1:2094[0-3]' 2>/dev/null || true
pkill -TERM -f 'run_gate_view_intraview_abc_prune90_70_50_0123.sh' 2>/dev/null || true
sleep 10
pkill -KILL -f 'server_pruning_policy.py .*--port 2094[0-3]' 2>/dev/null || true
pkill -KILL -f 'eval_libero_http.py .*127.0.0.1:2094[0-3]' 2>/dev/null || true

echo "[WATCH_C_ONLY] launch joint-trained C-only"
GATE_CHECKPOINT="${SELECTED_GATE}" \
RISK_HEAD_CHECKPOINT="${SELECTED_RISK}" \
PRUNE_RATES="${PRUNE_RATES}" \
EVAL_ROOT="${ONLINE_EVAL_ROOT}" \
PIPELINE_DIR="${OUT_ROOT}/online_joint_c_only" \
GPU_IDS="0 1 2 3" \
PORTS="20940 20941 20942 20943" \
RUN_PREFIX="joint_gate_risk_C_intraview" \
bash causal_pruning/scripts/run_gate_view_riskhead_c_only_4gpu.sh

if [[ -f "${SINGLE_RISK_GATE}" && -f "${SINGLE_RISK_HEAD}" ]]; then
  echo "[WATCH_C_ONLY] launch single-trained RiskHead C-only"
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
  echo "[WATCH_C_ONLY][WARN] missing single risk inputs, skip single-trained C-only"
fi

echo "[WATCH_C_ONLY] $(date -Is) ALL DONE"
