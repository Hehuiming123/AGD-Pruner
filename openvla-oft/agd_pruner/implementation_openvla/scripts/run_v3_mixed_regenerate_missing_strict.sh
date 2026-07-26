#!/usr/bin/env bash
set -euo pipefail

cd .
source ~/miniconda3/bin/activate openvla-oft

export PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Use all currently idle label GPUs for one suite at a time.  This avoids the
# two-process memory contention that caused skipped samples in the previous run.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2,3,4}"
export OPENVLA_LLM_SHARD_MAX_MEMORY="${OPENVLA_LLM_SHARD_MAX_MEMORY:-5GiB}"

OUT_DIR="${OUT_DIR:-outputs/causal_pruning_v3_mixed_self_residual_labels}"
PIPELINE_DIR="${PIPELINE_DIR:-outputs/v3_mixed_label_regenerate_strict}"
CALIB_SPLIT12="${CALIB_SPLIT12:-outputs/v3_mixed_label_pipeline_split12/calibration/mixed_label_calibration_summary.json}"
CALIB_SPLIT34="${CALIB_SPLIT34:-outputs/v3_mixed_label_pipeline_split34/calibration/mixed_label_calibration_summary.json}"

mkdir -p "${PIPELINE_DIR}/logs" "${OUT_DIR}"
exec > >(tee -a "${PIPELINE_DIR}/pipeline.log") 2>&1

echo "[V3_STRICT_REGEN] start $(date -Is)"
echo "[V3_STRICT_REGEN] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[V3_STRICT_REGEN] OPENVLA_LLM_SHARD_MAX_MEMORY=${OPENVLA_LLM_SHARD_MAX_MEMORY}"

rm -f "${OUT_DIR}/gradient_labels_libero_object.pkl" \
      "${OUT_DIR}/gradient_labels_libero_object_summary.json" \
      "${OUT_DIR}/gradient_labels_libero_10.pkl" \
      "${OUT_DIR}/gradient_labels_libero_10_summary.json"

echo "[V3_STRICT_REGEN] regenerate libero_object"
python causal_pruning/common/generate_mixed_labels.py \
  --suites libero_object \
  --output_dir "${OUT_DIR}" \
  --calibration_json "${CALIB_SPLIT12}" \
  --samples_per_episode 20 \
  --lambda_max 0.3 \
  --mid_weight 0.2 \
  --outlier_weight 0.05 \
  --no_attention \
  --overwrite \
  --strict_no_missing \
  --device cuda \
  --dtype bf16 \
  > "${PIPELINE_DIR}/logs/generate_libero_object_strict.log" 2>&1

echo "[V3_STRICT_REGEN] regenerate libero_10"
python causal_pruning/common/generate_mixed_labels.py \
  --suites libero_10 \
  --output_dir "${OUT_DIR}" \
  --calibration_json "${CALIB_SPLIT34}" \
  --samples_per_episode 20 \
  --lambda_max 0.3 \
  --mid_weight 0.2 \
  --outlier_weight 0.05 \
  --no_attention \
  --overwrite \
  --strict_no_missing \
  --device cuda \
  --dtype bf16 \
  > "${PIPELINE_DIR}/logs/generate_libero_10_strict.log" 2>&1

python - <<'PY'
import json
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
    p = root / f"gradient_labels_{suite}_summary.json"
    if not p.exists():
        raise SystemExit(f"[V3_STRICT_REGEN][ERROR] missing summary: {suite}")
    obj = json.loads(p.read_text())
    n = int(obj.get("num_labels", -1))
    fail = int(obj.get("num_failures", -1))
    if n != exp or fail != 0:
        raise SystemExit(
            f"[V3_STRICT_REGEN][ERROR] {suite}: labels={n}/{exp}, failures={fail}"
        )
    rows[suite] = {"num_labels": n, "num_failures": fail}
out = Path("outputs/v3_mixed_label_regenerate_strict/STRICT_VALIDATION.json")
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"[V3_STRICT_REGEN] strict validation passed: {out}")
PY

echo "[V3_STRICT_REGEN] done $(date -Is)"
