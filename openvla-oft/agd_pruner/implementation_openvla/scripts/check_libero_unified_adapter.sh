#!/usr/bin/env bash
set -euo pipefail

cd .

BENCHMARK_FAMILY="${BENCHMARK_FAMILY:-auto}"
SUITE="${SUITE:-libero_spatial}"

python -m causal_pruning.common.libero_benchmark_adapter \
  --benchmark_family "${BENCHMARK_FAMILY}" \
  --suite "${SUITE}"
