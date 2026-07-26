#!/usr/bin/env bash
set -euo pipefail

cd .
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

OUT_DIR="${OUT_DIR:-outputs/causal_pruning_v3_mixed_self_residual_labels}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/v3_mixed_label_regenerate_strict_parallel}"
CALIB_SPLIT12="${CALIB_SPLIT12:-outputs/v3_mixed_label_pipeline_split12/calibration/mixed_label_calibration_summary.json}"
CALIB_SPLIT34="${CALIB_SPLIT34:-outputs/v3_mixed_label_pipeline_split34/calibration/mixed_label_calibration_summary.json}"

# Default: regenerate only the two suites that were previously incomplete.
SUITES="${SUITES:-libero_object libero_10}"
# Use disjoint device groups.  Examples:
#   DEVICE_MAP_LIBERO_OBJECT=1
#   DEVICE_MAP_LIBERO_10=2
# or, safer on 24GB cards:
#   DEVICE_MAP_LIBERO_OBJECT=1,2
#   DEVICE_MAP_LIBERO_10=3,4
DEVICE_MAP_LIBERO_OBJECT="${DEVICE_MAP_LIBERO_OBJECT:-1,2}"
DEVICE_MAP_LIBERO_10="${DEVICE_MAP_LIBERO_10:-3,4}"
OPENVLA_LLM_SHARD_MAX_MEMORY="${OPENVLA_LLM_SHARD_MAX_MEMORY:-6GiB}"

mkdir -p "${PIPELINE_DIR}/logs" "${OUT_DIR}"
exec > >(tee -a "${PIPELINE_DIR}/pipeline.log") 2>&1

echo "[V3_STRICT_PARALLEL] start $(date -Is)"
echo "[V3_STRICT_PARALLEL] OUT_DIR=${OUT_DIR}"
echo "[V3_STRICT_PARALLEL] SUITES=${SUITES}"
echo "[V3_STRICT_PARALLEL] object devices=${DEVICE_MAP_LIBERO_OBJECT}"
echo "[V3_STRICT_PARALLEL] libero_10 devices=${DEVICE_MAP_LIBERO_10}"
echo "[V3_STRICT_PARALLEL] OPENVLA_LLM_SHARD_MAX_MEMORY=${OPENVLA_LLM_SHARD_MAX_MEMORY}"

run_suite() {
  local suite="$1"
  local devices="$2"
  local calib="$3"
  local log="${PIPELINE_DIR}/logs/generate_${suite}_strict.log"

  rm -f "${OUT_DIR}/gradient_labels_${suite}.pkl" \
        "${OUT_DIR}/gradient_labels_${suite}_summary.json"

  echo "[V3_STRICT_PARALLEL] launch ${suite} on CUDA_VISIBLE_DEVICES=${devices}"
  (
    export CUDA_VISIBLE_DEVICES="${devices}"
    export OPENVLA_LLM_SHARD_MAX_MEMORY
    # If exactly one device is exposed, avoid unnecessary auto-sharding.
    if [[ "${devices}" != *,* ]]; then
      export OPENVLA_DISABLE_LLM_SHARD=1
    else
      export OPENVLA_DISABLE_LLM_SHARD=0
    fi
    python causal_pruning/common/generate_mixed_labels.py \
      --suites "${suite}" \
      --output_dir "${OUT_DIR}" \
      --calibration_json "${calib}" \
      --samples_per_episode 20 \
      --lambda_max 0.3 \
      --mid_weight 0.2 \
      --outlier_weight 0.05 \
      --no_attention \
      --overwrite \
      --strict_no_missing \
      --device cuda \
      --dtype bf16
  ) > "${log}" 2>&1 &
  echo $! > "${PIPELINE_DIR}/logs/generate_${suite}.pid"
}

for suite in ${SUITES}; do
  case "${suite}" in
    libero_object)
      run_suite "${suite}" "${DEVICE_MAP_LIBERO_OBJECT}" "${CALIB_SPLIT12}"
      ;;
    libero_10)
      run_suite "${suite}" "${DEVICE_MAP_LIBERO_10}" "${CALIB_SPLIT34}"
      ;;
    *)
      echo "[V3_STRICT_PARALLEL][ERROR] Unsupported suite for this missing-label script: ${suite}" >&2
      exit 2
      ;;
  esac
done

status=0
for pid_file in "${PIPELINE_DIR}"/logs/generate_*.pid; do
  [[ -e "${pid_file}" ]] || continue
  pid="$(cat "${pid_file}")"
  echo "[V3_STRICT_PARALLEL] waiting pid=${pid} (${pid_file})"
  if ! wait "${pid}"; then
    echo "[V3_STRICT_PARALLEL][ERROR] pid=${pid} failed" >&2
    status=1
  fi
done
if [[ "${status}" != "0" ]]; then
  exit "${status}"
fi

python - <<'PY'
import json
import pickle
from pathlib import Path

root = Path("outputs/causal_pruning_v3_mixed_self_residual_labels")
expected = {
    "libero_spatial": 8640,
    "libero_object": 9080,
    "libero_goal": 8560,
    "libero_10": 7580,
}
rows = {}
for suite, exp in expected.items():
    summary_path = root / f"gradient_labels_{suite}_summary.json"
    label_path = root / f"gradient_labels_{suite}.pkl"
    if not summary_path.exists() or not label_path.exists():
        raise SystemExit(f"[V3_STRICT_PARALLEL][ERROR] missing files for {suite}")
    obj = json.loads(summary_path.read_text())
    n = int(obj.get("num_labels", -1))
    fail = int(obj.get("num_failures", -1))
    with label_path.open("rb") as f:
        records = pickle.load(f)
    if n != exp or fail != 0 or len(records) != exp:
        raise SystemExit(
            f"[V3_STRICT_PARALLEL][ERROR] {suite}: "
            f"summary={n}, pkl={len(records)}, expected={exp}, failures={fail}"
        )
    rows[suite] = {"num_labels": n, "pkl_len": len(records), "num_failures": fail}

out = Path("outputs/v3_mixed_label_regenerate_strict_parallel/STRICT_VALIDATION.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"[V3_STRICT_PARALLEL] strict validation passed: {out}")
PY

echo "[V3_STRICT_PARALLEL] done $(date -Is)"
