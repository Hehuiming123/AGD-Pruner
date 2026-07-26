#!/usr/bin/env bash
set -euo pipefail

# The current 4-7 process was launched from the older A/B/C script.  Keep its
# useful A90 and B90 outputs, stop it before spending time on C, then continue
# with A/B only for prune70 and prune50.

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1

EVAL_ROOT="${EVAL_ROOT:-outputs/riskhead_noview_gateview_abc_eval_20260612_063023}"
OLD_PGID="${OLD_PGID:-3494473}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/riskhead_noview_gateview_abc_4567_20260612_063023/ab_recovery}"
V3MIX_GATE="${V3MIX_GATE:-outputs/causal_pruning_v3mix_pure20_conservative_evidence/gate_sweep/v3mix_pure20_B_allrank_lr5e5_p1024/best.pt}"
mkdir -p "${PIPELINE_DIR}"
echo $$ > "${PIPELINE_DIR}/watcher.pid"
exec > >(tee -a "${PIPELINE_DIR}/watcher.log") 2>&1

echo "[AB_RECOVERY_4567] $(date -Is) start"
echo "[AB_RECOVERY_4567] wait A90 and B90 in EVAL_ROOT=${EVAL_ROOT}"
echo "[AB_RECOVERY_4567] OLD_PGID=${OLD_PGID}"

python - <<'PY' "${EVAL_ROOT}"
import json, sys, time
from pathlib import Path

root = Path(sys.argv[1])
suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
targets = []
for prefix in ["gate_view_A_dynamic_budget_only", "gate_view_B_evidence_intraview"]:
    for suite in suites:
        targets.append(f"{prefix}_gate_{suite}_prune90_50x10tasks")

def count(name):
    p = root / name / "episodes.jsonl"
    n = s = 0
    if p.exists():
        with p.open() as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                n += 1
                s += int(bool(d.get("success", False)))
    return s, n

while True:
    rows = []
    done = True
    for name in targets:
        s, n = count(name)
        rows.append(f"{name}:{s}/{n}")
        done = done and n >= 500
    print("[AB_RECOVERY_4567] progress " + " | ".join(rows), flush=True)
    if done:
        break
    time.sleep(60)
PY

echo "[AB_RECOVERY_4567] A90/B90 complete; stopping old group ${OLD_PGID}"
if kill -0 "-${OLD_PGID}" 2>/dev/null; then
  kill "-${OLD_PGID}" || true
  sleep 20
  kill -9 "-${OLD_PGID}" 2>/dev/null || true
fi

echo "[AB_RECOVERY_4567] continue A/B for prune70 and prune50"
V3MIX_GATE="${V3MIX_GATE}" \
PRUNE_RATES="0.7 0.5" \
EVAL_ROOT="${EVAL_ROOT}" \
PIPELINE_DIR="${PIPELINE_DIR}/online_ab_70_50" \
bash causal_pruning/scripts/run_gate_view_intraview_ab_4567.sh

echo "[AB_RECOVERY_4567] $(date -Is) ALL DONE"
