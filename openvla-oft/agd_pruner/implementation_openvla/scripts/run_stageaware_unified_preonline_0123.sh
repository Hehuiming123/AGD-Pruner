#!/usr/bin/env bash
set -euo pipefail

# OpenVLA-OFT stage-aware V1/V2/V3 label+cache generation, followed by
# V3Mix Gate+RiskHead training.  The pruning wrapper freezes all model
# parameters during label extraction, so each suite can run on one 24GB GPU
# while gradients are kept only for projected visual tokens.

ROOT="."
cd "${ROOT}"
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OPENVLA_DISABLE_LLM_SHARD="${OPENVLA_DISABLE_LLM_SHARD:-1}"

STAMP="${STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
BASE="${BASE:-outputs/openvla_oft_stageaware_unified_${STAMP}}"
PARTS="${BASE}/parts"
LABELS="${BASE}/labels"
CACHE="${BASE}/cache"
LOGS="${BASE}/logs"
TRAIN_ROOT="${BASE}/joint_gate_risk"

mkdir -p "${PARTS}" "${LABELS}" "${CACHE}" "${LOGS}" "${TRAIN_ROOT}"
echo $$ > "${BASE}/pipeline.pid"
exec > >(tee -a "${BASE}/pipeline.log") 2>&1

echo "[STAGEAWARE] start $(date -Is)"
echo "[STAGEAWARE] BASE=${BASE}"
echo "[STAGEAWARE] OPENVLA_DISABLE_LLM_SHARD=${OPENVLA_DISABLE_LLM_SHARD}"
echo "[STAGEAWARE] worker0 suite=${WORKER0_SUITE:-libero_spatial}"
echo "[STAGEAWARE] worker1 suite=${WORKER1_SUITE:-libero_object}"
echo "[STAGEAWARE] worker2 suite=${WORKER2_SUITE:-libero_goal}"
echo "[STAGEAWARE] worker3 suite=${WORKER3_SUITE:-libero_10}"

run_worker() {
  local name="$1"
  local gpus="$2"
  shift 2
  local suites=("$@")
  echo "[STAGEAWARE] launch ${name} gpus=${gpus} suites=${suites[*]}"
  CUDA_VISIBLE_DEVICES="${gpus}" python causal_pruning/common/generate_stageaware_unified_labels_cache.py \
    --suites "${suites[@]}" \
    --output_dir "${PARTS}/${name}/labels" \
    --cache_output_root "${PARTS}/${name}/cache" \
    --no_attention \
    --image_storage none \
    --cache_versions "${CACHE_VERSIONS:-v3mix}" \
    --cache_shard_size "${CACHE_SHARD_SIZE:-512}" \
    --cache_dtype "${CACHE_DTYPE:-fp16}" \
    --subset_keep_ratios "${SUBSET_KEEP_RATIOS:-0.9,0.7,0.5,0.3,0.1}" \
    --subset_lambda_redundancy "${SUBSET_LAMBDA_REDUNDANCY:-0.05}" \
    --subset_candidate_ratio "${SUBSET_CANDIDATE_RATIO:-2.0}" \
    --subset_redundancy_mode "${SUBSET_REDUNDANCY_MODE:-greedy}" \
    --device cuda \
    --dtype bf16 \
    --overwrite \
    > "${LOGS}/${name}_label_cache.log" 2>&1
  echo "[STAGEAWARE] done ${name}"
}

run_worker "worker0" "0" "${WORKER0_SUITE:-libero_spatial}" &
pid0=$!
run_worker "worker1" "1" "${WORKER1_SUITE:-libero_object}" &
pid1=$!
run_worker "worker2" "2" "${WORKER2_SUITE:-libero_goal}" &
pid2=$!
run_worker "worker3" "3" "${WORKER3_SUITE:-libero_10}" &
pid3=$!

fail=0
wait "${pid0}" || fail=1
wait "${pid1}" || fail=1
wait "${pid2}" || fail=1
wait "${pid3}" || fail=1
if [[ "${fail}" != "0" ]]; then
  echo "[STAGEAWARE][ERROR] at least one label/cache worker failed" >&2
  exit 3
fi

echo "[STAGEAWARE] merging labels and caches"
python - <<'PY' "${BASE}" "${PARTS}" "${LABELS}" "${CACHE}" "${CACHE_VERSIONS:-v3mix}"
import json, shutil, sys
from pathlib import Path

base = Path(sys.argv[1])
parts = Path(sys.argv[2])
labels = Path(sys.argv[3])
cache = Path(sys.argv[4])
cache_versions = set(sys.argv[5].replace(",", " ").split())
for sub in ["labels_v1", "labels_v2", "labels_v3mix"]:
    (labels / sub).mkdir(parents=True, exist_ok=True)
for version in ["feature_cache_v1", "feature_cache_v2", "feature_cache_v3mix"]:
    short = version.replace("feature_cache_", "")
    if short not in cache_versions:
        continue
    (cache / f"{version}_merged" / "shards").mkdir(parents=True, exist_ok=True)

global_summary = {"parts": {}, "suites": {}}
for part in sorted(parts.glob("worker*")):
    summ = part / "labels" / "global_summary.json"
    if summ.exists():
        obj = json.loads(summ.read_text())
        global_summary["parts"][part.name] = obj
        global_summary["suites"].update(obj.get("suites", {}))
    for sub in ["labels_v1", "labels_v2", "labels_v3mix"]:
        src_dir = part / "labels" / sub
        if src_dir.exists():
            for p in src_dir.glob("gradient_labels_*"):
                shutil.copy2(p, labels / sub / p.name)

for version in ["feature_cache_v1", "feature_cache_v2", "feature_cache_v3mix"]:
    short = version.replace("feature_cache_", "")
    if short not in cache_versions:
        continue
    out_dir = cache / f"{version}_merged"
    out_index = {"version": f"openvla_oft_stageaware_{version}_merged_all_workers", "shards": []}
    total = 0
    for part in sorted(parts.glob("worker*")):
        src_merged = part / "cache" / f"{version}_merged"
        if not (src_merged / "index.json").exists():
            continue
        idx = json.loads((src_merged / "index.json").read_text())
        for key in ["subset_keep_ratios", "subset_redundancy"]:
            if key in idx:
                out_index[key] = idx[key]
        for info in idx["shards"]:
            src = src_merged / "shards" / info["file"]
            name = f"{part.name}_{info['file']}"
            dst = out_dir / "shards" / name
            shutil.copy2(src, dst)
            new_info = dict(info)
            new_info["file"] = name
            out_index["shards"].append(new_info)
            total += int(info.get("num_samples", 0))
    out_index["num_records"] = total
    (out_dir / "index.json").write_text(json.dumps(out_index, ensure_ascii=False, indent=2) + "\n")
    print(f"[MERGE] {version}: records={total} shards={len(out_index['shards'])} -> {out_dir}")

(labels / "global_summary.json").write_text(json.dumps(global_summary, ensure_ascii=False, indent=2) + "\n")
(base / "LABEL_CACHE_DONE").write_text("done\n")
print("[MERGE] labels ->", labels)
print("[MERGE] cache ->", cache)
PY

echo "[STAGEAWARE] starting V3Mix joint Gate+RiskHead training"
CACHE_DIR="${CACHE}/feature_cache_v3mix_merged" \
OUT_ROOT="${TRAIN_ROOT}" \
RUN_ONLINE_AFTER=0 \
PRUNE_RATES="0.9 0.7 0.5 0.3" \
bash causal_pruning/scripts/run_joint_gate_risk_noview_train_0123.sh

echo "[STAGEAWARE] finished $(date -Is)"
echo "[STAGEAWARE] labels=${LABELS}"
echo "[STAGEAWARE] cache=${CACHE}"
echo "[STAGEAWARE] selected_gate=$(cat "${TRAIN_ROOT}/selected_gate.txt" 2>/dev/null || true)"
echo "[STAGEAWARE] selected_risk=$(cat "${TRAIN_ROOT}/selected_risk_head.txt" 2>/dev/null || true)"
