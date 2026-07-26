#!/usr/bin/env bash
set -euo pipefail

# Wait until the current GPU 4-7 online evaluation on ports 20840-20843
# finishes, then run the V3mix evidence-soft + learned-risk hybrid tail repair
# experiment.
#
# Pipeline:
#   1. Wait for current 4-7 LIBERO server/client processes to exit.
#   2. Run a 512-state offline MSE sanity check.
#   3. If hybrid MSE is not worse than Gate by more than MSE_MAX_REL_REGRESSION,
#      run full online evaluation at prune90/70/50 on GPUs 4-7.
#
# 中文说明：
# 这个 watcher 不会杀当前 4-7 的实验。它只轮询 20840-20843 端口对应的
# OpenVLA-OFT server/client 进程，确认都退出后才启动新实验。离线 MSE 先
# 做守门，如果 hybrid 相比普通 Gate 明显劣化，就不会继续烧完整在线推理。

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/v3mix_evidence_hybrid_tail_after_4567_${STAMP}}"
EVAL_ROOT="${EVAL_ROOT:-outputs/v3mix_evidence_hybrid_tail_eval_after_4567_${STAMP}}"
LOG_DIR="${PIPELINE_DIR}/logs"
mkdir -p "${LOG_DIR}" "${EVAL_ROOT}"
echo $$ > "${PIPELINE_DIR}/watcher.pid"
exec > >(tee -a "${PIPELINE_DIR}/watcher.log") 2>&1

GPU_IDS="${GPU_IDS:-4 5 6 7}"
PORTS="${PORTS:-20840 20841 20842 20843}"
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5}"
OFFLINE_NUM_STATES="${OFFLINE_NUM_STATES:-512}"
MSE_MAX_REL_REGRESSION="${MSE_MAX_REL_REGRESSION:-1.02}"
WAIT_INTERVAL_S="${WAIT_INTERVAL_S:-120}"
POST_IDLE_GRACE_S="${POST_IDLE_GRACE_S:-180}"

V3MIX_GATE="${V3MIX_GATE:-outputs/causal_pruning_v3mix_pure20_conservative_evidence/gate_sweep/v3mix_pure20_B_allrank_lr5e5_p1024/best.pt}"
RISK_HEAD_CHECKPOINT="${RISK_HEAD_CHECKPOINT:-outputs/joint_gate_risk_noview_20260612_075832/sweep/joint_noview_A_sw010_rw003_lr3e4_e16_p1024/best_risk.pt}"
OFFLINE_LABEL_DIR="${OFFLINE_LABEL_DIR:-outputs/causal_pruning_v3_mixed_self_residual_labels}"

echo "[WATCH_HYBRID] $(date -Is) start"
echo "[WATCH_HYBRID] PIPELINE_DIR=${PIPELINE_DIR}"
echo "[WATCH_HYBRID] EVAL_ROOT=${EVAL_ROOT}"
echo "[WATCH_HYBRID] waiting ports=${PORTS}"
echo "[WATCH_HYBRID] GPU_IDS=${GPU_IDS} PRUNE_RATES=${PRUNE_RATES}"
echo "[WATCH_HYBRID] V3MIX_GATE=${V3MIX_GATE}"
echo "[WATCH_HYBRID] RISK_HEAD_CHECKPOINT=${RISK_HEAD_CHECKPOINT}"

for f in "${V3MIX_GATE}" "${RISK_HEAD_CHECKPOINT}"; do
  if [[ ! -f "${f}" ]]; then
    echo "[WATCH_HYBRID][ERROR] missing file: ${f}" >&2
    exit 2
  fi
done
if [[ ! -d "${OFFLINE_LABEL_DIR}" ]]; then
  echo "[WATCH_HYBRID][ERROR] missing OFFLINE_LABEL_DIR=${OFFLINE_LABEL_DIR}" >&2
  exit 2
fi

has_4567_eval_processes() {
  local pattern
  pattern="$(printf '%s|' ${PORTS})"
  pattern="${pattern%|}"
  # Match only the online server/client processes for these ports.  Avoid
  # broad process patterns that can accidentally catch unrelated shell commands.
  pgrep -af "server_pruning_policy.py .*--port (${pattern})|eval_libero_http.py .*127\\.0\\.0\\.1:(${pattern})" >/dev/null 2>&1
}

echo "[WATCH_HYBRID] waiting for current 4-7 online jobs to finish..."
while has_4567_eval_processes; do
  echo "[WATCH_HYBRID] $(date -Is) 4-7 still busy; sleeping ${WAIT_INTERVAL_S}s"
  sleep "${WAIT_INTERVAL_S}"
done
echo "[WATCH_HYBRID] $(date -Is) no 20840-20843 server/client detected; grace ${POST_IDLE_GRACE_S}s"
sleep "${POST_IDLE_GRACE_S}"
if has_4567_eval_processes; then
  echo "[WATCH_HYBRID] jobs reappeared during grace period; continue waiting"
  while has_4567_eval_processes; do
    echo "[WATCH_HYBRID] $(date -Is) 4-7 busy again; sleeping ${WAIT_INTERVAL_S}s"
    sleep "${WAIT_INTERVAL_S}"
  done
fi

echo "[WATCH_HYBRID] $(date -Is) running offline MSE gate"
OFFLINE_PIPE="${PIPELINE_DIR}/offline_precheck"
RUN_OFFLINE=1 RUN_ONLINE=0 \
PIPELINE_DIR="${OFFLINE_PIPE}" \
EVAL_ROOT="${EVAL_ROOT}" \
GPU_IDS="${GPU_IDS}" \
PORTS="${PORTS}" \
PRUNE_RATES="${PRUNE_RATES}" \
OFFLINE_NUM_STATES="${OFFLINE_NUM_STATES}" \
OFFLINE_LABEL_DIR="${OFFLINE_LABEL_DIR}" \
V3MIX_GATE="${V3MIX_GATE}" \
RISK_HEAD_CHECKPOINT="${RISK_HEAD_CHECKPOINT}" \
bash causal_pruning/scripts/run_v3mix_evidence_hybrid_tail_4gpu.sh

SUMMARY_JSON="${OFFLINE_PIPE}/offline_mse/oracle_summary.json"
if [[ ! -f "${SUMMARY_JSON}" ]]; then
  echo "[WATCH_HYBRID][ERROR] offline summary not found: ${SUMMARY_JSON}" >&2
  exit 3
fi

echo "[WATCH_HYBRID] checking offline MSE regression threshold ${MSE_MAX_REL_REGRESSION}"
python - "${SUMMARY_JSON}" "${MSE_MAX_REL_REGRESSION}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
threshold = float(sys.argv[2])
data = json.loads(path.read_text())
summary = data.get("summary", {})

gate_vals = []
guard_vals = []
by_keep = {}
for key, val in summary.items():
    parts = key.split("/")
    if len(parts) < 3:
        continue
    method = parts[1]
    keep = parts[2]
    by_keep.setdefault(keep, {})
    by_keep[keep].setdefault(method, []).append(float(val["mse"]))

bad = []
for keep, d in sorted(by_keep.items()):
    if "gate" not in d or "gate_guarded" not in d:
        continue
    gate = sum(d["gate"]) / len(d["gate"])
    guard = sum(d["gate_guarded"]) / len(d["gate_guarded"])
    ratio = guard / max(gate, 1e-12)
    gate_vals.append(gate)
    guard_vals.append(guard)
    print(f"[WATCH_HYBRID][MSE] {keep}: gate={gate:.8f} hybrid={guard:.8f} ratio={ratio:.4f}")
    if ratio > threshold:
        bad.append((keep, ratio))

if not gate_vals or not guard_vals:
    print("[WATCH_HYBRID][MSE][ERROR] missing gate/gate_guarded rows", file=sys.stderr)
    sys.exit(4)

overall_gate = sum(gate_vals) / len(gate_vals)
overall_guard = sum(guard_vals) / len(guard_vals)
overall_ratio = overall_guard / max(overall_gate, 1e-12)
print(f"[WATCH_HYBRID][MSE] overall: gate={overall_gate:.8f} hybrid={overall_guard:.8f} ratio={overall_ratio:.4f}")
if overall_ratio > threshold or bad:
    print(f"[WATCH_HYBRID][MSE][STOP] regression exceeds threshold={threshold}: {bad}", file=sys.stderr)
    sys.exit(5)
PY

echo "[WATCH_HYBRID] $(date -Is) offline MSE passed; running full online"
RUN_OFFLINE=0 RUN_ONLINE=1 \
PIPELINE_DIR="${PIPELINE_DIR}/online" \
EVAL_ROOT="${EVAL_ROOT}" \
GPU_IDS="${GPU_IDS}" \
PORTS="${PORTS}" \
PRUNE_RATES="${PRUNE_RATES}" \
OFFLINE_LABEL_DIR="${OFFLINE_LABEL_DIR}" \
V3MIX_GATE="${V3MIX_GATE}" \
RISK_HEAD_CHECKPOINT="${RISK_HEAD_CHECKPOINT}" \
bash causal_pruning/scripts/run_v3mix_evidence_hybrid_tail_4gpu.sh

echo "[WATCH_HYBRID] $(date -Is) ALL DONE"
