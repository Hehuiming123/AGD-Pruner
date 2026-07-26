# Unified LIBERO / LIBERO-Plus Evaluation

这套接口用于让标准 LIBERO 和 LIBERO-Plus 共用同一套 OpenVLA-OFT pruning server-client 评测框架。

核心思想：

```text
OpenVLA-OFT pruning server:
  负责加载模型、Gate、剪枝策略，并暴露 /act HTTP 接口。

Unified LIBERO client:
  负责加载 LIBERO 或 LIBERO-Plus benchmark/env，
  将当前帧图像、wrist 图像、语言指令、state 发送给同一个 /act 接口。
```

因此剪枝方法、Gate 权重、V1/V2 标签逻辑、V1.1/V1.2/V1.3/V1.4 selector 都不需要因为 LIBERO-Plus 单独重写。需要切换的只是仿真 benchmark 环境。

## Files

```text
causal_pruning/common/libero_benchmark_adapter.py
  统一解析 LIBERO / LIBERO-Plus suite、task 数量、max_steps、category metadata。

causal_pruning/common/eval_libero_http.py
  原在线评测 client，现在支持 --benchmark_family auto|libero|libero_plus。

causal_pruning/scripts/run_libero_unified_http_eval.sh
  统一评测入口。

causal_pruning/scripts/check_libero_unified_adapter.sh
  非 GPU smoke check，只验证 benchmark 是否能被当前 Python 环境识别。
```

## Standard LIBERO

在 `openvla-oft` 环境中检查：

```bash
source ~/miniconda3/bin/activate openvla-oft
cd .

BENCHMARK_FAMILY=libero \
SUITE=libero_spatial \
bash causal_pruning/scripts/check_libero_unified_adapter.sh
```

运行 client：

```bash
VERSION=v1 \
BENCHMARK_FAMILY=libero \
SUITE=libero_spatial \
SERVER=http://127.0.0.1:18080 \
NUM_TRIALS=50 \
OUTPUT_DIR=outputs/libero_unified_eval \
RUN_NAME=v1_libero_spatial \
bash causal_pruning/scripts/run_libero_unified_http_eval.sh
```

## LIBERO-Plus

LIBERO-Plus 仍然通过 `libero.libero` 包名暴露 benchmark，因此必须在 LIBERO-Plus 环境中运行 client，并让 `PYTHONPATH` 指向 LIBERO-Plus checkout。

示例：

```bash
source /path/to/libero-plus/conda/bin/activate
export LIBERO_HOME=/path/to/LIBERO-plus
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export PYTHONPATH=.:${LIBERO_HOME}:${PYTHONPATH}
export MUJOCO_GL=osmesa

cd .

BENCHMARK_FAMILY=libero_plus \
SUITE=libero_goal \
bash causal_pruning/scripts/check_libero_unified_adapter.sh
```

运行 LIBERO-Plus client：

```bash
VERSION=v1 \
BENCHMARK_FAMILY=libero_plus \
SUITE=libero_goal \
SERVER=http://127.0.0.1:18080 \
NUM_TRIALS=1 \
TASK_START=0 \
TASK_END=100 \
OUTPUT_DIR=outputs/libero_plus_unified_eval \
RUN_NAME=v1_libero_plus_goal_0_100 \
bash causal_pruning/scripts/run_libero_unified_http_eval.sh
```

## Important Notes

- 标准 LIBERO 和 LIBERO-Plus 不能在同一个 Python 进程里同时加载两套 `libero` 包；统一框架的含义是同一套 client/server 代码，不是同一进程动态切包。
- LIBERO-Plus 任务数量很大，建议用 `TASK_START` / `TASK_END` 分片并行跑。
- `--max_steps` 可以覆盖默认步数。如果 LIBERO-Plus 新 suite 不在默认表里，需要显式设置 `MAX_STEPS=...`。
- 如果 LIBERO-Plus 提供 `task_classification.json`，summary 中会额外写入 `category_stats`，用于按扰动类型统计成功率。

## Smoke Checks Performed

已完成：

```bash
python -m py_compile \
  causal_pruning/common/libero_benchmark_adapter.py \
  causal_pruning/common/eval_libero_http.py

bash -n causal_pruning/scripts/run_libero_unified_http_eval.sh
bash -n causal_pruning/scripts/check_libero_unified_adapter.sh

python causal_pruning/v1_self_action/eval_libero_http.py \
  --benchmark_family auto \
  --task_suite_name libero_spatial \
  --task_start 0 \
  --task_end 0 \
  --num_trials_per_task 0
```

最后一个检查不会启动 rollout，也不会占用 GPU，只验证统一评测链路可以解析 suite 并写出 summary。
