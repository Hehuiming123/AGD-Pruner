# VLA-IAP Style Training-Free Pruning for OpenVLA-OFT

本实现复现 `../VLA剪枝/VLA-IAP.pdf` 中的核心思想，用于后续在 OpenVLA-OFT + LIBERO 上做在线推理对比。它不训练 Gate，也不在线求梯度，所有选择都发生在 LLM forward 之前，并真实删除视觉 token。

## 方法对应关系

VLA-IAP 的核心是 interaction-aligned pruning：不要只看单一注意力，而是结合语义、运动和几何先验，并根据语义目标与运动区域是否对齐来决定保守或激进剪枝。

本实现对应为：

- `Semantic prior`: projected visual token 与 instruction embedding 的 cosine similarity。
- `Motion prior`: 当前帧与上一帧的灰度差分，并使用 EMA 做短期历史累积。
- `Geometric prior`: Sobel-like edge energy，池化到 token grid。
- `IoU dynamic strategy`: 计算 semantic mask 与 motion mask 的 IoU。
- `Low IoU`: conservative mode，更依赖 semantic + geometry，只过滤明显背景。
- `High IoU`: aggressive interaction mode，聚焦 `semantic ∪ motion`，并用 geometry anchor 保护边界。

最终保留 token 数严格等于固定预算 `K`，因此 prune30/prune50/prune70/prune90 可以和 Gate/FastV 等方法公平比较。

## 代码入口

- Selector: `causal_pruning/common/vla_iap_selector.py`
- Server integration: `causal_pruning/common/server_pruning_policy.py`
- 4-GPU online eval script: `causal_pruning/scripts/run_vla_iap_online_eval_4gpu.sh`

## 默认参数

```text
IAP_SEMANTIC_TOP_RATIO=0.35
IAP_MOTION_TOP_RATIO=0.35
IAP_GEOMETRIC_TOP_RATIO=0.20
IAP_IOU_THRESHOLD=0.20
IAP_MOTION_DECAY=0.80
IAP_MIN_VIEW_SHARE=0.15
IAP_MAX_VIEW_SHARE=0.85
```

`IAP_MIN_VIEW_SHARE/IAP_MAX_VIEW_SHARE` 是 OpenVLA-OFT 双视角下的轻量保护，防止 global/wrist 任一视角被 training-free prior 完全删空。若想更贴近纯全局选择，可设为 `0.0/1.0`。

## 启动示例

```bash
cd .
source ~/miniconda3/bin/activate openvla-oft

GPU_IDS="4 5 6 7" \
PORTS="19180 19181 19182 19183" \
PRUNE_RATES="0.3 0.5 0.7 0.9" \
EVAL_ROOT="outputs/vla_iap_openvla_oft_online_eval" \
PIPELINE_DIR="outputs/vla_iap_openvla_oft_online_eval_pipeline" \
RUN_PREFIX="openvla_oft_vla_iap" \
nohup bash causal_pruning/scripts/run_vla_iap_online_eval_4gpu.sh \
  > outputs/vla_iap_openvla_oft_online_eval/nohup.log 2>&1 &
```

单 server 测试示例：

```bash
VERSION=v1 \
SUITE=libero_spatial \
METHOD=vla_iap \
SELECTION_POLICY=vla_iap \
PRUNE_RATE=0.7 \
GPU_ID=0 \
PORT=19180 \
bash causal_pruning/scripts/start_pruning_policy_server.sh
```

## 注意

该实现是 training-free baseline，用于对比我们的方法。它没有使用 gradient-causal Gate，因此在线 `score_ms` 主要为空或很小，主要额外开销来自 semantic/motion/geometric prior 的轻量计算。
