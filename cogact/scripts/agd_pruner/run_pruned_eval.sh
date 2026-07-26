#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/agd_pruner:$PWD:$PWD/sim_cogact:${PYTHONPATH:-}"

python agd_pruner/agd_cogact/run_pruned_eval.py \
  --checkpoint "${CHECKPOINT:-checkpoints/CogACT-Base}" \
  --ranker "${RANKER:-agd_pruner/weights/ranker_10k.pt}" \
  --prune_rate "${PRUNE_RATE:-0.70}" \
  --lambda_sp "${LAMBDA_SP:-0.1}"
