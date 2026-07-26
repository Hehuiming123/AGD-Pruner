#!/usr/bin/env bash
set -euo pipefail

# Single-GPU latency benchmark for the paper protocol.
#
# Default protocol requested on 2026-06-17:
#   7 methods * 4 pruning ratios * 4 suites * 10 rollouts = 1120 rollouts.
#
# The script runs one server and one client at a time on a single GPU so that
# policy/action-chunk latency is not affected by multi-GPU contention.

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

VERSION="${VERSION:-v1}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-19380}"
SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"
TASK_IDS="${TASK_IDS:-0}"
NUM_TRIALS="${NUM_TRIALS:-10}"
PRUNE_RATES="${PRUNE_RATES:-0.3 0.5 0.7 0.9}"
BENCH_METHODS="${BENCH_METHODS:-ours fastv vla_iap vla_adp specprune_vla vla_pruner vla_cache}"
RUN_FULL_BASELINE="${RUN_FULL_BASELINE:-1}"
STRICT_PAPER_BACKENDS="${STRICT_PAPER_BACKENDS:-0}"
ALLOW_LOCAL_REPRO_BACKENDS="${ALLOW_LOCAL_REPRO_BACKENDS:-1}"

# Ours: gate-only setting, no risk head. This is the best 70%-rate setting the
# user selected for latency comparison.
GATE_CHECKPOINT="${GATE_CHECKPOINT:-outputs/causal_pruning_v3mix_pure20_conservative_evidence/gate_sweep/v3mix_pure20_B_allrank_lr5e5_p1024/best.pt}"
RISK_HEAD_CHECKPOINT="${RISK_HEAD_CHECKPOINT:-}"
OURS_SELECTION_POLICY="${OURS_SELECTION_POLICY:-topk}"

VALIDATE_ONLY="${VALIDATE_ONLY:-0}"
WAIT_FOR_GPU_IDLE="${WAIT_FOR_GPU_IDLE:-1}"
GPU_IDLE_MEM_MB="${GPU_IDLE_MEM_MB:-1024}"
GPU_IDLE_POLL_S="${GPU_IDLE_POLL_S:-60}"
SERVER_START_TIMEOUT_S="${SERVER_START_TIMEOUT_S:-900}"
WARMUP_REQUESTS="${WARMUP_REQUESTS:-1}"

STAMP="${STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
RUN_PREFIX="${RUN_PREFIX:-latency_paper_protocol_task${TASK_IDS// /_}_n${NUM_TRIALS}}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/latency_paper_protocol_${STAMP}}"
EVAL_ROOT="${EVAL_ROOT:-${PIPELINE_DIR}/eval}"

mkdir -p "${PIPELINE_DIR}/logs" "${EVAL_ROOT}"
exec > >(tee -a "${PIPELINE_DIR}/pipeline.log") 2>&1

echo "[LATENCY-PAPER] start $(date -Is)"
echo "[LATENCY-PAPER] GPU_ID=${GPU_ID} PORT=${PORT}"
echo "[LATENCY-PAPER] SUITES=${SUITES}"
echo "[LATENCY-PAPER] TASK_IDS=${TASK_IDS} NUM_TRIALS=${NUM_TRIALS}"
echo "[LATENCY-PAPER] PRUNE_RATES=${PRUNE_RATES}"
echo "[LATENCY-PAPER] BENCH_METHODS=${BENCH_METHODS}"
echo "[LATENCY-PAPER] RUN_FULL_BASELINE=${RUN_FULL_BASELINE}"
echo "[LATENCY-PAPER] STRICT_PAPER_BACKENDS=${STRICT_PAPER_BACKENDS}"
echo "[LATENCY-PAPER] WARMUP_REQUESTS=${WARMUP_REQUESTS}"
echo "[LATENCY-PAPER] PIPELINE_DIR=${PIPELINE_DIR}"
echo "[LATENCY-PAPER] EVAL_ROOT=${EVAL_ROOT}"

write_backend_manifest() {
  cat > "${PIPELINE_DIR}/backend_manifest.csv" <<'CSV'
method_key,display_name,pruning_position,latency_backend,notes
ours,Ours,pre-LLM,local_gate_only_pre_llm,Gate-only ours with V3Mix causal gate checkpoint; real pre-LLM visual-token deletion; no RiskHead prediction in the latency setting.
fastv,FastV,layer pruning,external_add_oft_fastv,Uses add-oft FastV implementation; visual tokens are pruned inside the LLaMA forward after fastv_k.
vla_iap,VLA-IAP,pre-LLM,local_paper_reproduction_selector,No official source is wired here; this is the local paper-faithful pre-LLM interaction-aligned reproduction with real token deletion.
vla_adp,VLA-ADP,pre-LLM,external_vla_adp,Uses local VLA-ADP open-source implementation with qk_keep_ratio mapped from prune rate.
specprune_vla,SpecPrune-VLA,pre-LLM,local_paper_reproduction_selector,No official source is wired here; this is the local paper-faithful SpecPrune-VLA pre-LLM reproduction with real token deletion.
vla_pruner,VLA-Pruner,layer pruning,external_add_oft_vla_pruner,Uses add-oft VLA-Pruner implementation; visual tokens are pruned inside the LLaMA forward after vla_pruner_layer.
vla_cache,VLA-Cache,KV cache,external_add_oft_vla_cache,Uses add-oft VLA-Cache implementation with temporal KV reuse; FLOPs need runtime reuse stats and are not inferred from prune ratio.
CSV
  cat > "${PIPELINE_DIR}/README.md" <<EOF
# Latency Paper Protocol

- created: $(date -Is)
- suites: \`${SUITES}\`
- task ids: \`${TASK_IDS}\`
- rollouts per selected task: \`${NUM_TRIALS}\`
- pruning rates: \`${PRUNE_RATES}\`
- methods: \`${BENCH_METHODS}\`
- primary output: \`${PIPELINE_DIR}/latency_paper_protocol_summary.md\`

Important: \`backend_manifest.csv\` records whether a method is running a local
paper-style/original backend or a local reproduction selector. For a strict
paper-only latency table, run with \`STRICT_PAPER_BACKENDS=1\`; the script will
stop if a requested method does not have an original backend wired in.

The \`pruning_position\` column is the intended paper-table position:
Ours/VLA-IAP/VLA-ADP/SpecPrune-VLA are \`pre-LLM\`, FastV/VLA-Pruner are
\`layer pruning\`, and VLA-Cache must be true \`KV cache\`.
EOF
}

write_backend_manifest

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -e "${path}" ]]; then
    echo "[LATENCY-PAPER][ERROR] missing ${label}: ${path}" >&2
    exit 2
  fi
}

validate_method_backend() {
  local method="$1"
  case "${method}" in
    ours|fastv|vla_adp|vla_pruner|vla_cache)
      return 0
      ;;
    vla_iap|specprune_vla)
      if [[ "${STRICT_PAPER_BACKENDS}" == "1" ]]; then
        echo "[LATENCY-PAPER][ERROR] ${method} currently maps to a local reproduction backend. Wire an external original adapter or run with STRICT_PAPER_BACKENDS=0." >&2
        exit 2
      fi
      if [[ "${ALLOW_LOCAL_REPRO_BACKENDS}" != "1" ]]; then
        echo "[LATENCY-PAPER][ERROR] ${method} currently maps to a local reproduction backend. Set ALLOW_LOCAL_REPRO_BACKENDS=1 or remove this method." >&2
        exit 2
      fi
      return 0
      ;;
    *)
      echo "[LATENCY-PAPER][ERROR] unknown method: ${method}" >&2
      exit 2
      ;;
  esac
}

require_file "${GATE_CHECKPOINT}" "gate checkpoint"
for method_key in ${BENCH_METHODS}; do
  validate_method_backend "${method_key}"
done

if [[ "${VALIDATE_ONLY}" == "1" ]]; then
  echo "[LATENCY-PAPER][VALIDATE] checking scripts and imports only"
  bash -n causal_pruning/scripts/start_pruning_policy_server.sh
  bash -n causal_pruning/scripts/start_fastv_pruning_policy_server.sh
  bash -n causal_pruning/scripts/run_latency_external_add_oft_eval.sh
  bash -n causal_pruning/scripts/run_latency_external_vla_adp_eval.sh
  bash -n causal_pruning/scripts/run_libero_http_eval.sh
  bash -n causal_pruning/scripts/run_latency_paper_protocol_single_gpu.sh
  bash -n causal_pruning/scripts/watch_and_run_latency_paper_protocol.sh
  bash -n causal_pruning/scripts/status_latency_paper_protocol.sh
  python -m py_compile causal_pruning/common/summarize_latency_subset.py
  python - <<PY
from pathlib import Path
suites = "${SUITES}".split()
tasks = "${TASK_IDS}".split()
methods = "${BENCH_METHODS}".split()
rates = "${PRUNE_RATES}".split()
num_trials = int("${NUM_TRIALS}")
print("[LATENCY-PAPER][VALIDATE] root:", Path("${ROOT}"))
print("[LATENCY-PAPER][VALIDATE] checkpoint exists:", Path("${GATE_CHECKPOINT}").exists())
print("[LATENCY-PAPER][VALIDATE] planned rollout count:", len(suites) * len(tasks) * num_trials * len(methods) * len(rates))
print("[LATENCY-PAPER][VALIDATE] full baseline rollout count:", len(suites) * len(tasks) * num_trials if "${RUN_FULL_BASELINE}" == "1" else 0)
print("[LATENCY-PAPER][VALIDATE] manifest:", Path("${PIPELINE_DIR}") / "backend_manifest.csv")
PY
  echo "[LATENCY-PAPER][VALIDATE] ok"
  exit 0
fi

gpu_mem_used() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU_ID}" | head -1 | tr -d ' '
}

wait_gpu_idle() {
  if [[ "${WAIT_FOR_GPU_IDLE}" != "1" ]]; then
    return 0
  fi
  echo "[LATENCY-PAPER] waiting for GPU ${GPU_ID} memory <= ${GPU_IDLE_MEM_MB} MiB"
  while true; do
    local used
    used="$(gpu_mem_used || echo 999999)"
    if [[ "${used}" =~ ^[0-9]+$ ]] && (( used <= GPU_IDLE_MEM_MB )); then
      echo "[LATENCY-PAPER] GPU ${GPU_ID} idle enough: ${used} MiB"
      return 0
    fi
    echo "[LATENCY-PAPER] GPU ${GPU_ID} busy: ${used} MiB; sleep ${GPU_IDLE_POLL_S}s"
    sleep "${GPU_IDLE_POLL_S}"
  done
}

kill_port_server() {
  local port="$1"
  local pids
  pids="$(pgrep -f "server_pruning_policy.py.*--port ${port}|server_fastv_pruning_policy.py.*--port ${port}" || true)"
  if [[ -n "${pids}" ]]; then
    echo "[LATENCY-PAPER] killing stale server(s) on port ${port}: ${pids}"
    kill ${pids} >/dev/null 2>&1 || true
    sleep 5
    pids="$(pgrep -f "server_pruning_policy.py.*--port ${port}|server_fastv_pruning_policy.py.*--port ${port}" || true)"
    if [[ -n "${pids}" ]]; then
      echo "[LATENCY-PAPER] force killing stale server(s) on port ${port}: ${pids}"
      kill -9 ${pids} >/dev/null 2>&1 || true
      sleep 2
    fi
  fi
}

wait_server() {
  local port="$1"
  local start
  start="$(date +%s)"
  while true; do
    if python - <<PY >/dev/null 2>&1
import requests
requests.get("http://127.0.0.1:${port}/metadata", timeout=5).raise_for_status()
PY
    then
      return 0
    fi
    if (( $(date +%s) - start > SERVER_START_TIMEOUT_S )); then
      echo "[LATENCY-PAPER][ERROR] timeout waiting for port ${port}" >&2
      return 1
    fi
    sleep 5
  done
}

cleanup() {
  kill_port_server "${PORT}" || true
}
trap cleanup EXIT

prune_tag() {
  python - <<PY
prune = float("${1}")
print(f"prune{int(round(prune * 100)):02d}")
PY
}

run_client() {
  local suite="$1"
  local run_name="$2"
  VERSION="${VERSION}" SUITE="${suite}" SERVER="http://127.0.0.1:${PORT}" NUM_TRIALS="${NUM_TRIALS}" \
    TASK_IDS="${TASK_IDS}" OUTPUT_DIR="${EVAL_ROOT}" RUN_NAME="${run_name}" \
    bash causal_pruning/scripts/run_libero_http_eval.sh \
    > "${PIPELINE_DIR}/logs/${run_name}_client.log" 2>&1
}

run_local_warmup() {
  local suite="$1"
  local run_name="$2"
  if (( WARMUP_REQUESTS <= 0 )); then
    return 0
  fi
  echo "[LATENCY-PAPER] warmup local server requests=${WARMUP_REQUESTS} run=${run_name}"
  python - <<PY
import json
import numpy as np
import requests

url = "http://127.0.0.1:${PORT}/act"
img = np.zeros((224, 224, 3), dtype=np.uint8).tolist()
payload = {
    "images": [img, img],
    "instruction": "pick up the object",
    "state": [0.0] * 8,
    "stream_id": "${suite}:${run_name}:warmup",
    "reset_temporal": True,
    "task_id": 0,
    "episode_idx": -1,
    "step": 0,
}
for i in range(int("${WARMUP_REQUESTS}")):
    payload["reset_temporal"] = i == 0
    resp = requests.post(url, json=payload, timeout=300)
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        raise RuntimeError(data["error"])
print("[LATENCY-PAPER] warmup ok", json.dumps({"requests": int("${WARMUP_REQUESTS}")}))
PY
}

start_local_server() {
  local suite="$1"
  local method="$2"
  local prune="$3"
  local selection_policy="$4"
  local run_name="$5"

  if [[ "${method}" == "fastv" ]]; then
    VERSION="${VERSION}" SUITE="${suite}" METHOD="fastv" PRUNE_RATE="${prune}" GPU_ID="${GPU_ID}" PORT="${PORT}" \
      FASTV_K="${FASTV_K:-3}" FASTV_QUERY_MODE="${FASTV_QUERY_MODE:-last_token}" GLOBAL_TOPK="${FASTV_GLOBAL_TOPK:-1}" \
      bash causal_pruning/scripts/start_fastv_pruning_policy_server.sh \
      > "${PIPELINE_DIR}/logs/${run_name}_server.log" 2>&1 &
  else
    VERSION="${VERSION}" SUITE="${suite}" METHOD="${method}" PRUNE_RATE="${prune}" GPU_ID="${GPU_ID}" PORT="${PORT}" \
      GATE_CHECKPOINT="${GATE_CHECKPOINT}" RISK_HEAD_CHECKPOINT="${RISK_HEAD_CHECKPOINT}" \
      SELECTION_POLICY="${selection_policy}" RISK_MODE="${RISK_MODE:-prune_rate}" \
      VIEW_MIN_BUDGET_SHARE="${VIEW_MIN_BUDGET_SHARE:-0.35}" VIEW_MAX_BUDGET_SHARE="${VIEW_MAX_BUDGET_SHARE:-0.65}" \
      TF_FASTV_K="${TF_FASTV_K:-3}" TF_VLA_PRUNER_LAYER="${TF_VLA_PRUNER_LAYER:-15}" \
      TF_SEMANTIC_WEIGHT="${TF_SEMANTIC_WEIGHT:-0.55}" TF_ACTION_WEIGHT="${TF_ACTION_WEIGHT:-0.45}" \
      TF_AV_HIST_W="${TF_AV_HIST_W:-3}" \
      bash causal_pruning/scripts/start_pruning_policy_server.sh \
      > "${PIPELINE_DIR}/logs/${run_name}_server.log" 2>&1 &
  fi
}

run_external_add_oft_setting() {
  local suite="$1"
  local method_key="$2"
  local prune="$3"
  local run_name="$4"

  echo "[LATENCY-PAPER] run external add-oft ${method_key} suite=${suite} prune=${prune} run=${run_name} start=$(date -Is)"
  METHOD_KEY="${method_key}" SUITE="${suite}" PRUNE_RATE="${prune}" GPU_ID="${GPU_ID}" \
    TASK_IDS="${TASK_IDS}" NUM_TRIALS="${NUM_TRIALS}" OUTPUT_DIR="${EVAL_ROOT}" RUN_NAME="${run_name}" \
    bash causal_pruning/scripts/run_latency_external_add_oft_eval.sh \
    > "${PIPELINE_DIR}/logs/${run_name}_external.log" 2>&1
  echo "[LATENCY-PAPER] done external add-oft ${run_name} $(date -Is)"
}

run_external_vla_adp_setting() {
  local suite="$1"
  local prune="$2"
  local run_name="$3"

  echo "[LATENCY-PAPER] run external VLA-ADP suite=${suite} prune=${prune} run=${run_name} start=$(date -Is)"
  SUITE="${suite}" PRUNE_RATE="${prune}" GPU_ID="${GPU_ID}" \
    TASK_IDS="${TASK_IDS}" NUM_TRIALS="${NUM_TRIALS}" OUTPUT_DIR="${EVAL_ROOT}" RUN_NAME="${run_name}" \
    bash causal_pruning/scripts/run_latency_external_vla_adp_eval.sh \
    > "${PIPELINE_DIR}/logs/${run_name}_external.log" 2>&1
  echo "[LATENCY-PAPER] done external VLA-ADP ${run_name} $(date -Is)"
}

run_setting() {
  local suite="$1"
  local method_key="$2"
  local prune="$3"

  local method="${method_key}"
  local selection_policy="${method_key}"
  if [[ "${method_key}" == "full" ]]; then
    method="full"
    selection_policy="topk"
  elif [[ "${method_key}" == "ours" ]]; then
    method="gate"
    selection_policy="${OURS_SELECTION_POLICY}"
  elif [[ "${method_key}" == "vla_cache" ]]; then
    method="vla_cache_prune"
    selection_policy="vla_cache_prune"
  elif [[ "${method_key}" == "vla_pruner" ]]; then
    method="vla_pruner"
    selection_policy="official_vla_pruner"
  elif [[ "${method_key}" == "fastv" ]]; then
    method="fastv"
    selection_policy="fastv"
  fi

  local tag run_name
  if [[ "${method_key}" == "full" ]]; then
    run_name="${RUN_PREFIX}_full_${suite}"
  else
    tag="$(prune_tag "${prune}")"
    run_name="${RUN_PREFIX}_${method_key}_${suite}_${tag}"
  fi
  if [[ -f "${EVAL_ROOT}/${run_name}/summary.json" ]]; then
    echo "[LATENCY-PAPER] skip existing ${run_name}"
    return 0
  fi

  echo "[LATENCY-PAPER] run ${method_key} suite=${suite} prune=${prune} backend=$(awk -F, -v m="${method_key}" 'NR>1 && $1==m {print $4}' "${PIPELINE_DIR}/backend_manifest.csv") start=$(date -Is)"
  if [[ "${method_key}" == "fastv" || "${method_key}" == "vla_pruner" || "${method_key}" == "vla_cache" ]]; then
    run_external_add_oft_setting "${suite}" "${method_key}" "${prune}" "${run_name}"
    return 0
  fi
  if [[ "${method_key}" == "vla_adp" ]]; then
    run_external_vla_adp_setting "${suite}" "${prune}" "${run_name}"
    return 0
  fi

  kill_port_server "${PORT}"
  start_local_server "${suite}" "${method}" "${prune}" "${selection_policy}" "${run_name}"
  local server_pid="$!"

  wait_server "${PORT}"
  python - <<PY
import json, requests
meta = requests.get("http://127.0.0.1:${PORT}/metadata", timeout=30).json()
print("[LATENCY-PAPER] server metadata:", json.dumps(meta, ensure_ascii=False))
PY
  run_local_warmup "${suite}" "${run_name}"
  run_client "${suite}" "${run_name}"

  kill "${server_pid}" >/dev/null 2>&1 || true
  wait "${server_pid}" >/dev/null 2>&1 || true
  kill_port_server "${PORT}"
  echo "[LATENCY-PAPER] done ${run_name} $(date -Is)"
}

wait_gpu_idle

if [[ "${RUN_FULL_BASELINE}" == "1" ]]; then
  for suite in ${SUITES}; do
    run_setting "${suite}" "full" "0.0"
  done
fi

for prune in ${PRUNE_RATES}; do
  for suite in ${SUITES}; do
    for method_key in ${BENCH_METHODS}; do
      run_setting "${suite}" "${method_key}" "${prune}"
    done
  done
done

python causal_pruning/common/summarize_latency_subset.py \
  --eval_root "${EVAL_ROOT}" \
  --run_prefix "${RUN_PREFIX}" \
  --suites ${SUITES} \
  --methods ${BENCH_METHODS} \
  --prune_rates ${PRUNE_RATES} \
  --output_csv "${PIPELINE_DIR}/latency_paper_protocol_summary.csv" \
  --output_md "${PIPELINE_DIR}/latency_paper_protocol_summary.md"

touch "${PIPELINE_DIR}/DONE"
echo "[LATENCY-PAPER] summary: ${PIPELINE_DIR}/latency_paper_protocol_summary.md"
echo "[LATENCY-PAPER] done $(date -Is)"
if [[ -n "${NOTIFY_CMD:-}" ]]; then
  bash -lc "${NOTIFY_CMD}" || true
fi
