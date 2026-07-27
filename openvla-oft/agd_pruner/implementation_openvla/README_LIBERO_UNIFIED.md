# Unified LIBERO Evaluation Interface

This note describes the shared OpenVLA-OFT server-client interface used for LIBERO-style evaluation. The goal is to keep the VLA policy server, token selector, and rollout client separate so that pruned and unpruned policies can be evaluated under the same task protocol.

## Components

```text
common/libero_benchmark_adapter.py
  Parses LIBERO suite names, task counts, maximum steps, and optional metadata.

common/eval_libero_http.py
  Sends images, language instructions, and robot state to the HTTP policy server.

scripts/run_libero_unified_http_eval.sh
  Runs rollout evaluation with a selected server endpoint and task suite.

scripts/check_libero_unified_adapter.sh
  Performs a lightweight environment check without launching full rollouts.
```

## Standard LIBERO

```bash
BENCHMARK_FAMILY=libero \
SUITE=libero_spatial \
bash scripts/check_libero_unified_adapter.sh
```

Example rollout client:

```bash
BENCHMARK_FAMILY=libero \
SUITE=libero_spatial \
SERVER=http://127.0.0.1:18080 \
NUM_TRIALS=50 \
OUTPUT_DIR=outputs/agd_pruner/libero_eval \
RUN_NAME=agd_libero_spatial \
bash scripts/run_libero_unified_http_eval.sh
```

## Notes

- The same client can evaluate unpruned and pruned servers by changing the server URL or pruning configuration.
- `TASK_START` and `TASK_END` can split large task sets across workers.
- `MAX_STEPS` can override the default rollout horizon when a benchmark variant requires it.
- Summary files record task success, timing, and the evaluation configuration needed to reproduce the run.
