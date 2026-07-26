#!/usr/bin/env bash
set -euo pipefail

# Four-GPU latency/FLOPs/FPS benchmark launcher.
#
# Protocol:
#   - one pruning ratio per GPU
#   - methods run sequentially on the same GPU for that ratio
#   - LIBERO subset: 10 tasks per suite, 1 rollout per task = 40 rollouts/method
#   - full baseline is repeated inside each pruning-ratio group as same-GPU reference

ROOT="."
cd "${ROOT}"

STAMP="${STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/latency_paper_protocol_4gpu_by_prune_${STAMP}}"
TASK_IDS="${TASK_IDS:-0 1 2 3 4 5 6 7 8 9}"
NUM_TRIALS="${NUM_TRIALS:-1}"
SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"
BENCH_METHODS="${BENCH_METHODS:-ours vla_iap vla_adp specprune_vla vla_pruner fastv vla_cache}"
WARMUP_REQUESTS="${WARMUP_REQUESTS:-2}"

mkdir -p "${PIPELINE_DIR}/logs"
exec > >(tee -a "${PIPELINE_DIR}/launcher.log") 2>&1

echo "[LATENCY-4GPU] start $(date -Is)"
echo "[LATENCY-4GPU] PIPELINE_DIR=${PIPELINE_DIR}"
echo "[LATENCY-4GPU] SUITES=${SUITES}"
echo "[LATENCY-4GPU] TASK_IDS=${TASK_IDS}"
echo "[LATENCY-4GPU] NUM_TRIALS=${NUM_TRIALS}"
echo "[LATENCY-4GPU] BENCH_METHODS=${BENCH_METHODS}"
echo "[LATENCY-4GPU] WARMUP_REQUESTS=${WARMUP_REQUESTS}"

declare -a GPUS=(4 5 6 7)
declare -a PRUNES=(0.3 0.5 0.7 0.9)
declare -a PORTS=(21430 21450 21470 21490)

pids=()
for i in "${!GPUS[@]}"; do
  gpu="${GPUS[$i]}"
  prune="${PRUNES[$i]}"
  port="${PORTS[$i]}"
  prune_tag="$(python - <<PY
print(f"prune{int(round(float('${prune}') * 100)):02d}")
PY
)"
  subdir="${PIPELINE_DIR}/${prune_tag}_gpu${gpu}"
  mkdir -p "${subdir}"
  echo "[LATENCY-4GPU] launch gpu=${gpu} prune=${prune} port=${port} subdir=${subdir}"
  (
    export GPU_ID="${gpu}"
    export PORT="${port}"
    export PRUNE_RATES="${prune}"
    export TASK_IDS="${TASK_IDS}"
    export NUM_TRIALS="${NUM_TRIALS}"
    export SUITES="${SUITES}"
    export BENCH_METHODS="${BENCH_METHODS}"
    export RUN_FULL_BASELINE=1
    export WAIT_FOR_GPU_IDLE=0
    export WARMUP_REQUESTS="${WARMUP_REQUESTS}"
    export PIPELINE_DIR="${subdir}"
    export EVAL_ROOT="${subdir}/eval"
    export RUN_PREFIX="latency_task0to9_n1_${prune_tag}"
    export TOKENIZERS_PARALLELISM=false
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
    bash causal_pruning/scripts/run_latency_paper_protocol_single_gpu.sh
  ) > "${PIPELINE_DIR}/logs/${prune_tag}_gpu${gpu}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

python - <<PY
import csv
from pathlib import Path

root = Path("${PIPELINE_DIR}")
csvs = sorted(root.glob("prune*_gpu*/latency_paper_protocol_summary.csv"))
rows = []
fields = None
for path in csvs:
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if fields is None:
            fields = ["source_dir"] + list(reader.fieldnames or [])
        for row in reader:
            row = {"source_dir": path.parent.name, **row}
            rows.append(row)
out = root / "latency_paper_protocol_all_prunes.csv"
if fields:
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

md = root / "latency_paper_protocol_all_prunes.md"
lines = [
    "# OpenVLA-OFT Latency/FLOPs/FPS Benchmark, Four-GPU by Pruning Ratio",
    "",
    f"- created: ${STAMP}",
    f"- suites: `${SUITES}`",
    f"- task ids: `${TASK_IDS}`",
    f"- trials per task: `${NUM_TRIALS}`",
    f"- methods: `${BENCH_METHODS}`",
    f"- warmup requests for local HTTP-server methods: `${WARMUP_REQUESTS}`",
    "",
    "## Per-Ratio Summaries",
    "",
]
for sub in sorted(root.glob("prune*_gpu*")):
    summary = sub / "latency_paper_protocol_summary.md"
    done = "DONE" if (sub / "DONE").exists() else "INCOMPLETE"
    lines.append(f"- `{sub.name}`: {done}; summary `{summary}`")
lines += [
    "",
    "## Combined CSV",
    "",
    f"- `{out}`" if fields else "- No per-ratio CSV found.",
    "",
]
md.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
print(f"[LATENCY-4GPU] combined_csv={out if fields else 'NA'}")
print(f"[LATENCY-4GPU] combined_md={md}")
PY

if [[ "${status}" == "0" ]]; then
  touch "${PIPELINE_DIR}/DONE"
  echo "[LATENCY-4GPU] PASS all pruning-ratio pipelines completed $(date -Is)"
else
  echo "[LATENCY-4GPU] FAIL at least one pruning-ratio pipeline failed $(date -Is)" >&2
fi
exit "${status}"
