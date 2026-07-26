#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-.}"
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

VERSION="${VERSION:-v1}"
EVAL_ROOT="${EVAL_ROOT:-outputs/fastv_openvla_oft_v1_online_eval}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/fastv_openvla_oft_v1_online_eval_pipeline}"
RUN_PREFIX="${RUN_PREFIX:-openvla_oft_v1_fastv_official}"
NUM_TRIALS="${NUM_TRIALS:-50}"
PRUNE_RATES="${PRUNE_RATES:-0.1 0.3 0.5 0.7}"
FASTV_K="${FASTV_K:-3}"
FASTV_QUERY_MODE="${FASTV_QUERY_MODE:-last_token}"
GLOBAL_TOPK="${GLOBAL_TOPK:-1}"
DTYPE="${DTYPE:-bf16}"

# Optional: copy an existing full-baseline online eval into this eval root so
# the final table can report speed/success relative to full inference.
FULL_BASELINE_ROOT="${FULL_BASELINE_ROOT:-outputs/causal_pruning_v1_gate_rank_online_eval_posfix}"
FULL_BASELINE_PREFIX="${FULL_BASELINE_PREFIX:-openvla_v1_rank_posfix_selected}"

SUITES=(libero_spatial libero_object libero_goal libero_10)
GPU_IDS=(${GPU_IDS:-0 1 2 3})
PORTS=(${PORTS:-18680 18681 18682 18683})

mkdir -p "${PIPELINE_DIR}/logs" "${EVAL_ROOT}"
exec > >(tee -a "${PIPELINE_DIR}/pipeline.log") 2>&1

echo "[FASTV_PIPELINE] $(date -Is) OpenVLA-OFT FastV online eval"
echo "[FASTV_PIPELINE] VERSION=${VERSION}"
echo "[FASTV_PIPELINE] EVAL_ROOT=${EVAL_ROOT}"
echo "[FASTV_PIPELINE] PIPELINE_DIR=${PIPELINE_DIR}"
echo "[FASTV_PIPELINE] RUN_PREFIX=${RUN_PREFIX}"
echo "[FASTV_PIPELINE] NUM_TRIALS=${NUM_TRIALS}"
echo "[FASTV_PIPELINE] PRUNE_RATES=${PRUNE_RATES}"
echo "[FASTV_PIPELINE] FASTV_K=${FASTV_K} FASTV_QUERY_MODE=${FASTV_QUERY_MODE} GLOBAL_TOPK=${GLOBAL_TOPK}"
echo "[FASTV_PIPELINE] GPU_IDS=${GPU_IDS[*]} PORTS=${PORTS[*]}"

export EVAL_ROOT PIPELINE_DIR RUN_PREFIX PRUNE_RATES

wait_server() {
  local port="$1"
  local timeout_s="${2:-900}"
  local start
  start=$(date +%s)
  while true; do
    if python - <<PY >/dev/null 2>&1
import requests
requests.get("http://127.0.0.1:${port}/metadata", timeout=5).raise_for_status()
PY
    then
      return 0
    fi
    if (( $(date +%s) - start > timeout_s )); then
      echo "[FASTV_SERVER][ERROR] timeout waiting for port ${port}" >&2
      return 1
    fi
    sleep 10
  done
}

check_server_metadata() {
  local port="$1"
  local method="$2"
  local prune="$3"
  python - <<PY
import math
import requests

meta = requests.get("http://127.0.0.1:${port}/metadata", timeout=30).json()
method = "${method}"
prune = float("${prune}")
got_method = meta.get("method")
got_prune = float(meta.get("prune_rate", -999))
if got_method != method or not math.isclose(got_prune, prune, rel_tol=0, abs_tol=1e-6):
    raise SystemExit(
        f"Server metadata mismatch on port ${port}: "
        f"expected method={method} prune={prune}, got {meta}"
    )
print(f"[FASTV_SERVER] verified port ${port}: method={got_method} prune={got_prune} meta={meta}")
PY
}

kill_port_server() {
  local port="$1"
  local pids
  pids="$(pgrep -f "server_fastv_pruning_policy.py.*--port ${port}|server_pruning_policy.py.*--port ${port}" || true)"
  if [[ -n "${pids}" ]]; then
    echo "[FASTV_SERVER] killing stale server(s) on port ${port}: ${pids}"
    kill ${pids} >/dev/null 2>&1 || true
    sleep 5
    pids="$(pgrep -f "server_fastv_pruning_policy.py.*--port ${port}|server_pruning_policy.py.*--port ${port}" || true)"
    if [[ -n "${pids}" ]]; then
      echo "[FASTV_SERVER] force killing stale server(s) on port ${port}: ${pids}"
      kill -9 ${pids} >/dev/null 2>&1 || true
      sleep 2
    fi
  fi
}

copy_full_baselines() {
  for suite in "${SUITES[@]}"; do
    local src="${FULL_BASELINE_ROOT}/${FULL_BASELINE_PREFIX}_full_${suite}_50x10tasks"
    local dst="${EVAL_ROOT}/${RUN_PREFIX}_full_${suite}_50x10tasks"
    if [[ -f "${dst}/summary.json" ]]; then
      continue
    fi
    if [[ -f "${src}/summary.json" ]]; then
      echo "[FASTV_PIPELINE] copy full baseline ${src} -> ${dst}"
      mkdir -p "${dst}"
      cp -a "${src}/." "${dst}/"
    else
      echo "[FASTV_PIPELINE][WARN] full baseline missing: ${src}"
    fi
  done
}

run_eval_group() {
  local prune="$1"; shift
  local tag="$1"; shift
  local ngpu="${#GPU_IDS[@]}"
  if (( ngpu < 1 )); then
    echo "[FASTV_EVAL][ERROR] GPU_IDS is empty" >&2
    return 1
  fi

  echo "[FASTV_EVAL] prune=${prune} tag=${tag} start=$(date -Is)"
  local status=0
  local start=0
  while (( start < ${#SUITES[@]} )); do
    local server_pids=()
    local active_ports=()
    local active_suites=()
    local active_run_names=()
    local client_pids=()

    echo "[FASTV_EVAL] prune=${prune} batch_start=${start} batch_gpus=${GPU_IDS[*]} batch_ports=${PORTS[*]}"
    for bi in $(seq 0 $((ngpu - 1))); do
      local port="${PORTS[$bi]}"
      kill_port_server "${port}"
    done

    for bi in $(seq 0 $((ngpu - 1))); do
      local i=$((start + bi))
      if (( i >= ${#SUITES[@]} )); then
        continue
      fi
      local suite="${SUITES[$i]}"
      local gpu="${GPU_IDS[$bi]}"
      local port="${PORTS[$bi]}"
      local run_name="${RUN_PREFIX}_fastv_${suite}_prune${tag}_50x10tasks"
      if [[ -f "${EVAL_ROOT}/${run_name}/summary.json" ]]; then
        echo "[FASTV_EVAL] skip existing ${run_name}"
        continue
      fi
      VERSION="${VERSION}" SUITE="${suite}" METHOD="fastv" PRUNE_RATE="${prune}" GPU_ID="${gpu}" PORT="${port}" \
        FASTV_K="${FASTV_K}" FASTV_QUERY_MODE="${FASTV_QUERY_MODE}" GLOBAL_TOPK="${GLOBAL_TOPK}" DTYPE="${DTYPE}" \
        bash causal_pruning/scripts/start_fastv_pruning_policy_server.sh \
        > "${PIPELINE_DIR}/logs/${run_name}_server.log" 2>&1 &
      server_pids+=("$!")
      active_ports+=("${port}")
      active_suites+=("${suite}")
      active_run_names+=("${run_name}")
    done

    for port in "${active_ports[@]}"; do
      wait_server "${port}" 900 || status=1
      check_server_metadata "${port}" "fastv" "${prune}" || status=1
    done

    for bi in "${!active_suites[@]}"; do
      local suite="${active_suites[$bi]}"
      local port="${active_ports[$bi]}"
      local run_name="${active_run_names[$bi]}"
      VERSION="${VERSION}" SUITE="${suite}" SERVER="http://127.0.0.1:${port}" NUM_TRIALS="${NUM_TRIALS}" \
        OUTPUT_DIR="${EVAL_ROOT}" RUN_NAME="${run_name}" \
        bash causal_pruning/scripts/run_libero_http_eval.sh \
        > "${PIPELINE_DIR}/logs/${run_name}_client.log" 2>&1 &
      client_pids+=("$!")
    done

    for pid in "${client_pids[@]}"; do
      wait "${pid}" || status=1
    done
    for pid in "${server_pids[@]}"; do
      kill "${pid}" >/dev/null 2>&1 || true
    done
    for pid in "${server_pids[@]}"; do
      wait "${pid}" >/dev/null 2>&1 || true
    done
    for port in "${active_ports[@]}"; do
      kill_port_server "${port}"
    done

    start=$((start + ngpu))
  done
  echo "[FASTV_EVAL] prune=${prune} done=$(date -Is) status=${status}"
  return "${status}"
}

write_summary() {
  python - <<'PY'
import csv
import json
import os
from pathlib import Path

suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
prunes = [float(x) for x in os.environ["PRUNE_RATES"].split()]
eval_root = Path(os.environ["EVAL_ROOT"])
pipeline_dir = Path(os.environ["PIPELINE_DIR"])
prefix = os.environ["RUN_PREFIX"]
rows = []
base = {}

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

for suite in suites:
    run = f"{prefix}_full_{suite}_50x10tasks"
    path = eval_root / run / "summary.json"
    if path.exists():
        obj = load(path)
        t = obj.get("chunk_timing_mean", {})
        base[suite] = obj
        rows.append({
            "method": "full", "suite": suite, "prune_rate": 0.0, "keep_ratio": 1.0,
            "episodes": obj.get("total_episodes"), "successes": obj.get("total_successes"),
            "success_rate": obj.get("success_rate"), "forward_ms": t.get("pruned_ms"),
            "policy_ms": t.get("total_server_ms"), "client_ms": t.get("client_roundtrip_ms"),
            "score_ms": t.get("score_ms"), "run_name": run, "summary_path": str(path),
        })
for prune in prunes:
    tag = f"{int(round(prune * 100)):02d}"
    for suite in suites:
        run = f"{prefix}_fastv_{suite}_prune{tag}_50x10tasks"
        path = eval_root / run / "summary.json"
        if not path.exists():
            rows.append({"method": "fastv", "suite": suite, "prune_rate": prune, "keep_ratio": 1 - prune, "missing": True, "run_name": run, "summary_path": str(path)})
            continue
        obj = load(path)
        t = obj.get("chunk_timing_mean", {})
        b = base.get(suite, {})
        bt = b.get("chunk_timing_mean", {})
        sr = obj.get("success_rate")
        bsr = b.get("success_rate")
        rows.append({
            "method": "fastv", "suite": suite, "prune_rate": prune, "keep_ratio": 1 - prune,
            "episodes": obj.get("total_episodes"), "successes": obj.get("total_successes"),
            "success_rate": sr, "baseline_success_rate": bsr,
            "success_vs_baseline_pct": None if not bsr else 100.0 * sr / bsr,
            "forward_ms": t.get("pruned_ms"), "policy_ms": t.get("total_server_ms"),
            "client_ms": t.get("client_roundtrip_ms"), "score_ms": t.get("score_ms"),
            "forward_speedup": None if not bt.get("pruned_ms") or not t.get("pruned_ms") else bt["pruned_ms"] / t["pruned_ms"],
            "policy_speedup": None if not bt.get("total_server_ms") or not t.get("total_server_ms") else bt["total_server_ms"] / t["total_server_ms"],
            "client_speedup": None if not bt.get("client_roundtrip_ms") or not t.get("client_roundtrip_ms") else bt["client_roundtrip_ms"] / t["client_roundtrip_ms"],
            "run_name": run, "summary_path": str(path),
        })

fields = ["method","suite","prune_rate","keep_ratio","episodes","successes","success_rate","baseline_success_rate","success_vs_baseline_pct","forward_ms","policy_ms","client_ms","score_ms","forward_speedup","policy_speedup","client_speedup","run_name","summary_path","missing"]
pipeline_dir.mkdir(parents=True, exist_ok=True)
detail = pipeline_dir / "online_detail.csv"
with detail.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

agg = []
for prune in [0.0] + prunes:
    vals = [r for r in rows if not r.get("missing") and abs(float(r.get("prune_rate", 0.0)) - prune) < 1e-9]
    if not vals:
        continue
    episodes = sum(int(r.get("episodes") or 0) for r in vals)
    successes = sum(int(r.get("successes") or 0) for r in vals)
    def wmean(key):
        xs = [(r.get(key), int(r.get("episodes") or 0)) for r in vals if r.get(key) is not None]
        den = sum(n for _, n in xs)
        return None if not den else sum(float(x) * n for x, n in xs) / den
    agg.append({
        "method": "full" if prune == 0.0 else "fastv",
        "prune_rate": prune,
        "keep_ratio": 1 - prune,
        "suites": len(vals),
        "episodes": episodes,
        "successes": successes,
        "success_rate": None if not episodes else successes / episodes,
        "success_vs_baseline_pct": wmean("success_vs_baseline_pct"),
        "forward_ms": wmean("forward_ms"),
        "policy_ms": wmean("policy_ms"),
        "client_ms": wmean("client_ms"),
        "score_ms": wmean("score_ms"),
        "forward_speedup": wmean("forward_speedup"),
        "policy_speedup": wmean("policy_speedup"),
        "client_speedup": wmean("client_speedup"),
    })

aggregate = pipeline_dir / "online_aggregate.csv"
with aggregate.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(agg[0].keys()) if agg else ["method"])
    w.writeheader()
    w.writerows(agg)

def pct(x):
    return "NA" if x is None else f"{100 * float(x):.1f}%"
def rel(x):
    return "NA" if x is None else f"{float(x):.1f}%"
def num(x):
    return "NA" if x is None else f"{float(x):.2f}"

lines = [
    "# OpenVLA-OFT FastV Online LIBERO Comparison",
    "",
    "| method | prune | keep | suites | episodes | success | vs full success | forward speedup | policy speedup | client speedup | policy ms | score ms |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for r in agg:
    lines.append(
        f"| {r['method']} | {r['prune_rate']:.1f} | {r['keep_ratio']:.1f} | {r['suites']} | {r['episodes']} | "
        f"{pct(r['success_rate'])} | {rel(r['success_vs_baseline_pct'])} | {num(r['forward_speedup'])}x | "
        f"{num(r['policy_speedup'])}x | {num(r['client_speedup'])}x | {num(r['policy_ms'])} | {num(r['score_ms'])} |"
    )
lines += ["", f"Detail CSV: `{detail}`", f"Aggregate CSV: `{aggregate}`"]
md = pipeline_dir / "online_comparison.md"
md.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
print(f"wrote {detail}")
print(f"wrote {aggregate}")
print(f"wrote {md}")
PY
}

copy_full_baselines
for prune in ${PRUNE_RATES}; do
  tag="$(python - <<PY
prune = float("${prune}")
print(f"{int(round(prune * 100)):02d}")
PY
)"
  run_eval_group "${prune}" "${tag}"
  write_summary
done

write_summary
echo "[FASTV_PIPELINE] done at $(date -Is)"
echo "[FASTV_PIPELINE] final markdown: ${PIPELINE_DIR}/online_comparison.md"
