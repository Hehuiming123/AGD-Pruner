#!/usr/bin/env bash
set -euo pipefail

# Run VLA-Pruner from the freshly cloned official repository:
#   ../VLA-Pruner/src/openvla-oft
#
# This script intentionally keeps the author's OpenVLA-OFT evaluation path and
# layer-wise VLA-Pruner implementation. We only replace checkpoint paths, GPU
# ids, output paths, and pruning ratios so the benchmark matches our local
# LIBERO setup.
#
# 中文说明：
# 这里直接调用用户新下载的 VLA-Pruner 官方源码目录，不使用我们之前的
# VLA-Pruner-add-oft worktree，也不接入我们的 server-client / pre-LLM
# token deletion 逻辑。剪枝算法、fastv_forward、layer-wise pruning 等均按
# 官方源码执行；本脚本只负责本地路径、GPU、日志和剪枝率调度。

ROOT=".."
OFFICIAL_ROOT="${OFFICIAL_ROOT:-${ROOT}/VLA-Pruner/src/openvla-oft}"
DEPS_ROOT="${DEPS_ROOT:-${ROOT}/.deps/vla_pruner_official_min}"

source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${DEPS_ROOT}:${OFFICIAL_ROOT}/transformers/src:${OFFICIAL_ROOT}:${PYTHONPATH:-}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
PIPELINE_DIR="${PIPELINE_DIR:-${ROOT}/openvla-oft/outputs/vla_pruner_source_official_${STAMP}}"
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

# fastv_r is the official pruning ratio. 0.9/0.7/0.5 correspond to
# retaining 10%/30%/50% visual tokens after the official FastV layer.
PRUNE_RATES="${PRUNE_RATES:-0.9 0.7 0.5}"
NUM_TRIALS="${NUM_TRIALS:-50}"

# Author script defaults.
FASTV_K="${FASTV_K:-3}"
VLA_PRUNER_LAYER="${VLA_PRUNER_LAYER:-15}"
VLA_PRUNER_MODE="${VLA_PRUNER_MODE:-semantic_action}"
SEED="${SEED:-7}"

if [[ "${#GPU_IDS[@]}" -ne 4 ]]; then
  echo "[VLA_PRUNER_SOURCE][ERROR] GPU_IDS must contain exactly 4 ids." >&2
  exit 2
fi

if [[ ! -f "${OFFICIAL_ROOT}/experiments/robot/libero/run_libero_eval.py" ]]; then
  echo "[VLA_PRUNER_SOURCE][ERROR] Missing official run_libero_eval.py under ${OFFICIAL_ROOT}" >&2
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
  local run_id="source_official_vla_pruner_${suite}_prune${tag}"
  local suite_log_dir="${RESULT_ROOT}/${run_id}"
  mkdir -p "${suite_log_dir}"

  echo "[VLA_PRUNER_SOURCE] $(date -Is) start ${run_id} gpu=${gpu} ckpt=${ckpt}"
  CUDA_VISIBLE_DEVICES="${gpu}" python experiments/robot/libero/run_libero_eval.py \
    --use_vla_cache False \
    --use_fastv False \
    --use_vla_pruner True \
    --pretrained_checkpoint "${ckpt}" \
    --task_suite_name "${suite}" \
    --fastv_k "${FASTV_K}" \
    --fastv_r "${prune}" \
    --vla_pruner_layer "${VLA_PRUNER_LAYER}" \
    --vla_pruner_mode "${VLA_PRUNER_MODE}" \
    --seed "${SEED}" \
    --run_id_note "source-official-prune${tag}" \
    --num_trials_per_task "${NUM_TRIALS}" \
    --save_rollout_videos False \
    --use_wandb False \
    --local_log_dir "${suite_log_dir}" \
    > "${LOG_DIR}/${run_id}.stdout.log" 2>&1
  echo "[VLA_PRUNER_SOURCE] $(date -Is) done ${run_id}"
}

{
  echo "[VLA_PRUNER_SOURCE] $(date -Is) official source eval start"
  echo "[VLA_PRUNER_SOURCE] OFFICIAL_ROOT=${OFFICIAL_ROOT}"
  echo "[VLA_PRUNER_SOURCE] DEPS_ROOT=${DEPS_ROOT}"
  echo "[VLA_PRUNER_SOURCE] PIPELINE_DIR=${PIPELINE_DIR}"
  echo "[VLA_PRUNER_SOURCE] RESULT_ROOT=${RESULT_ROOT}"
  echo "[VLA_PRUNER_SOURCE] GPU_IDS=${GPU_IDS[*]}"
  echo "[VLA_PRUNER_SOURCE] PRUNE_RATES=${PRUNE_RATES}"
  echo "[VLA_PRUNER_SOURCE] fastv_k=${FASTV_K} fastv_r=<prune_rate> layer=${VLA_PRUNER_LAYER} mode=${VLA_PRUNER_MODE} seed=${SEED}"
} | tee -a "${PIPELINE_DIR}/pipeline.log"

for prune in ${PRUNE_RATES}; do
  echo "[VLA_PRUNER_SOURCE] $(date -Is) prune=${prune} begin 4-suite parallel" | tee -a "${PIPELINE_DIR}/pipeline.log"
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
    echo "[VLA_PRUNER_SOURCE][ERROR] prune=${prune} has failed suite(s); check ${LOG_DIR}" | tee -a "${PIPELINE_DIR}/pipeline.log"
    exit 1
  fi
  echo "[VLA_PRUNER_SOURCE] $(date -Is) prune=${prune} all suites done" | tee -a "${PIPELINE_DIR}/pipeline.log"
done

python - <<'PY' "${RESULT_ROOT}" "${PIPELINE_DIR}/source_official_summary.csv" "${PIPELINE_DIR}/source_official_summary.md"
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
for d in sorted(root.glob("source_official_vla_pruner_*_prune*")):
    log_files = sorted(d.glob("EVAL-*.txt"))
    if not log_files:
        continue
    text = log_files[-1].read_text(errors="ignore")
    m = pat.search(text)
    total = tot_pat.search(text)
    succ = succ_pat.search(text)
    name = d.name
    parts = name.replace("source_official_vla_pruner_", "").rsplit("_prune", 1)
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
lines = ["# VLA-Pruner Official Source Summary", "", "Source root: `../VLA-Pruner/src/openvla-oft`", ""]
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

echo "[VLA_PRUNER_SOURCE] $(date -Is) ALL DONE" | tee -a "${PIPELINE_DIR}/pipeline.log"
echo "[VLA_PRUNER_SOURCE] summary: ${PIPELINE_DIR}/source_official_summary.md" | tee -a "${PIPELINE_DIR}/pipeline.log"
