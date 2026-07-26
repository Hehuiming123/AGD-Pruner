#!/usr/bin/env bash
set -euo pipefail

# Run the official VLA-Pruner add-oft implementation on LIBERO.
#
# This is intentionally different from our pre-LLM token deletion server path:
# it executes the official add-oft OpenVLA-OFT code, where visual tokens are
# pruned inside the LLaMA forward after layer fastv_k via fastv_forward.
# 中文说明：
# 这里严格调用 VLA-Pruner 官方 add-oft 分支的 run_libero_eval.py。
# 剪枝发生在 LLaMA 第 fastv_k 层之后的 hidden states 上，而不是我们方法
# 使用的 LLM 前 token deletion。因此它是“官方层内剪枝复现”，用于公平对比
# 原论文算法行为。

ROOT=".."
OFFICIAL_ROOT="${OFFICIAL_ROOT:-${ROOT}/VLA-Pruner-add-oft/src/openvla-oft}"
DEPS_ROOT="${DEPS_ROOT:-${ROOT}/.deps/vla_pruner_official_min}"

source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${DEPS_ROOT}:${OFFICIAL_ROOT}/transformers/src:${OFFICIAL_ROOT}:${PYTHONPATH:-}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
PIPELINE_DIR="${PIPELINE_DIR:-${ROOT}/openvla-oft/outputs/vla_pruner_official_layerwise_${STAMP}}"
if [[ "${PIPELINE_DIR}" != /* ]]; then
  PIPELINE_DIR="${ROOT}/openvla-oft/${PIPELINE_DIR}"
fi
LOG_DIR="${PIPELINE_DIR}/logs"
RESULT_ROOT="${RESULT_ROOT:-${PIPELINE_DIR}/official_logs}"
if [[ "${RESULT_ROOT}" != /* ]]; then
  RESULT_ROOT="${ROOT}/openvla-oft/${RESULT_ROOT}"
fi
mkdir -p "${LOG_DIR}" "${RESULT_ROOT}"
echo $$ > "${PIPELINE_DIR}/pipeline.pid"

SUITES=(libero_spatial libero_object libero_goal libero_10)
CHECKPOINTS=(
  checkpoints/openvla_oft/libero_spatial
  checkpoints/openvla_oft/libero_object
  checkpoints/openvla_oft/libero_goal
  checkpoints/openvla_oft/libero_10
)
GPU_IDS=(${GPU_IDS:-4 5 6 7})
# Keep this aligned with our main LIBERO pruning grid by default.
# fastv_r is the official pruning ratio, so 0.9/0.7/0.5/0.3 mean
# retaining 10%/30%/50%/70% of visual tokens after the official FastV layer.
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5 0.3}"
NUM_TRIALS="${NUM_TRIALS:-50}"

# Official add-oft defaults from README_VLA_Pruner.md.
FASTV_K="${FASTV_K:-3}"
VLA_PRUNER_LAYER="${VLA_PRUNER_LAYER:-15}"
VLA_PRUNER_MODE="${VLA_PRUNER_MODE:-semantic_action}"
SEMANTIC_WEIGHT="${SEMANTIC_WEIGHT:-0.5}"
ACTION_WEIGHT="${ACTION_WEIGHT:-0.5}"
AV_HIST_W="${AV_HIST_W:-3}"
AV_DECAY="${AV_DECAY:-0.8}"
ACTION_HORIZON="${ACTION_HORIZON:-0}"

if [[ "${#GPU_IDS[@]}" -ne 4 ]]; then
  echo "[VLA_PRUNER_OFFICIAL][ERROR] GPU_IDS must contain exactly 4 ids." >&2
  exit 2
fi

cd "${OFFICIAL_ROOT}"

run_one_suite() {
  local prune="$1"
  local suite="$2"
  local ckpt="$3"
  local gpu="$4"
  local tag
  tag="$(awk -v p="${prune}" 'BEGIN { printf "%02d", int(p * 100 + 0.5) }')"
  local run_id="official_layerwise_vla_pruner_${suite}_prune${tag}"
  local suite_log_dir="${RESULT_ROOT}/${run_id}"
  mkdir -p "${suite_log_dir}"

  echo "[VLA_PRUNER_OFFICIAL] $(date -Is) start ${run_id} gpu=${gpu} ckpt=${ckpt}"
  CUDA_VISIBLE_DEVICES="${gpu}" python experiments/robot/libero/run_libero_eval.py \
    --pretrained_checkpoint "${ckpt}" \
    --task_suite_name "${suite}" \
    --num_trials_per_task "${NUM_TRIALS}" \
    --use_vla_cache False \
    --use_fastv False \
    --use_vla_pruner True \
    --fastv_k "${FASTV_K}" \
    --fastv_r "${prune}" \
    --vla_pruner_layer "${VLA_PRUNER_LAYER}" \
    --vla_pruner_mode "${VLA_PRUNER_MODE}" \
    --vla_pruner_semantic_weight "${SEMANTIC_WEIGHT}" \
    --vla_pruner_action_weight "${ACTION_WEIGHT}" \
    --vla_pruner_av_hist_w "${AV_HIST_W}" \
    --vla_pruner_av_decay "${AV_DECAY}" \
    --vla_pruner_action_horizon "${ACTION_HORIZON}" \
    --save_rollout_videos False \
    --use_wandb False \
    --run_id_note "official-layerwise-prune${tag}" \
    --local_log_dir "${suite_log_dir}" \
    > "${LOG_DIR}/${run_id}.stdout.log" 2>&1
  echo "[VLA_PRUNER_OFFICIAL] $(date -Is) done ${run_id}"
}

{
  echo "[VLA_PRUNER_OFFICIAL] $(date -Is) official layerwise eval start"
  echo "[VLA_PRUNER_OFFICIAL] OFFICIAL_ROOT=${OFFICIAL_ROOT}"
  echo "[VLA_PRUNER_OFFICIAL] DEPS_ROOT=${DEPS_ROOT}"
  echo "[VLA_PRUNER_OFFICIAL] PIPELINE_DIR=${PIPELINE_DIR}"
  echo "[VLA_PRUNER_OFFICIAL] RESULT_ROOT=${RESULT_ROOT}"
  echo "[VLA_PRUNER_OFFICIAL] GPU_IDS=${GPU_IDS[*]}"
  echo "[VLA_PRUNER_OFFICIAL] PRUNE_RATES=${PRUNE_RATES}"
  echo "[VLA_PRUNER_OFFICIAL] fastv_k=${FASTV_K} fastv_r=<prune_rate> layer=${VLA_PRUNER_LAYER} mode=${VLA_PRUNER_MODE}"
  echo "[VLA_PRUNER_OFFICIAL] weights semantic=${SEMANTIC_WEIGHT} action=${ACTION_WEIGHT} av_hist_w=${AV_HIST_W} av_decay=${AV_DECAY}"
} | tee -a "${PIPELINE_DIR}/pipeline.log"

for prune in ${PRUNE_RATES}; do
  echo "[VLA_PRUNER_OFFICIAL] $(date -Is) prune=${prune} begin 4-suite parallel" | tee -a "${PIPELINE_DIR}/pipeline.log"
  pids=()
  for i in "${!SUITES[@]}"; do
    run_one_suite "${prune}" "${SUITES[$i]}" "${CHECKPOINTS[$i]}" "${GPU_IDS[$i]}" &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
  done
  if [[ "${status}" -ne 0 ]]; then
    echo "[VLA_PRUNER_OFFICIAL][ERROR] prune=${prune} has failed suite(s); check ${LOG_DIR}" | tee -a "${PIPELINE_DIR}/pipeline.log"
    exit 1
  fi
  echo "[VLA_PRUNER_OFFICIAL] $(date -Is) prune=${prune} all suites done" | tee -a "${PIPELINE_DIR}/pipeline.log"
done

python - <<'PY' "${RESULT_ROOT}" "${PIPELINE_DIR}/official_layerwise_summary.csv" "${PIPELINE_DIR}/official_layerwise_summary.md"
import csv
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
csv_path = Path(sys.argv[2])
md_path = Path(sys.argv[3])
rows = []
pat = re.compile(r"Overall success rate:\s*([0-9.]+)\s*\(([0-9.]+)%\)")
tot_pat = re.compile(r"Total episodes:\s*(\d+)")
succ_pat = re.compile(r"Total successes:\s*(\d+)")
for d in sorted(root.glob("official_layerwise_vla_pruner_*_prune*")):
    log_files = sorted(d.glob("EVAL-*.txt"))
    if not log_files:
        continue
    text = log_files[-1].read_text(errors="ignore")
    m = pat.search(text)
    total = tot_pat.search(text)
    succ = succ_pat.search(text)
    name = d.name
    parts = name.replace("official_layerwise_vla_pruner_", "").rsplit("_prune", 1)
    suite, prune_tag = parts[0], parts[1]
    rows.append({
        "suite": suite,
        "prune_rate": int(prune_tag) / 100.0,
        "successes": int(succ.group(1)) if succ else "",
        "episodes": int(total.group(1)) if total else "",
        "success_rate": float(m.group(1)) if m else "",
        "success_percent": float(m.group(2)) if m else "",
        "log": str(log_files[-1]),
    })

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["suite", "prune_rate", "successes", "episodes", "success_rate", "success_percent", "log"])
    writer.writeheader()
    writer.writerows(rows)

by_prune = {}
for r in rows:
    by_prune.setdefault(r["prune_rate"], []).append(r)
lines = ["# Official Layerwise VLA-Pruner Summary", ""]
for prune in sorted(by_prune, reverse=True):
    group = by_prune[prune]
    succ = sum(int(r["successes"]) for r in group if r["successes"] != "")
    ep = sum(int(r["episodes"]) for r in group if r["episodes"] != "")
    rate = succ / ep if ep else 0
    lines += [f"## Prune {int(prune*100)}%", "", f"Overall: {succ}/{ep} = {rate*100:.2f}%", ""]
    lines += ["| suite | success |", "|---|---:|"]
    for r in group:
        lines.append(f"| {r['suite']} | {r['successes']}/{r['episodes']} = {float(r['success_percent']):.2f}% |")
    lines.append("")
md_path.write_text("\n".join(lines) + "\n")
print(f"wrote {csv_path}")
print(f"wrote {md_path}")
PY

echo "[VLA_PRUNER_OFFICIAL] $(date -Is) ALL DONE" | tee -a "${PIPELINE_DIR}/pipeline.log"
echo "[VLA_PRUNER_OFFICIAL] summary: ${PIPELINE_DIR}/official_layerwise_summary.md" | tee -a "${PIPELINE_DIR}/pipeline.log"
