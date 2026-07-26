#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/agd_pruner:$PWD:${PYTHONPATH:-}"

python agd_pruner/agd_openvla_oft/run_pruned_eval.py \
  --checkpoint "${CHECKPOINT:-checkpoints/openvla_oft/libero_all}" \
  --ranker "${RANKER:-agd_pruner/weights/ranker_10k.pt}" \
  --prune_rate "${PRUNE_RATE:-0.70}" \
  --lambda_sp "${LAMBDA_SP:-0.1}" \
  --q_min "${Q_MIN:-0.35}" \
  --q_max "${Q_MAX:-0.65}"
