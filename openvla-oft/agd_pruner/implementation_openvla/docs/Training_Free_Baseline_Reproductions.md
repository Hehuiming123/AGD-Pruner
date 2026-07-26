# Training-Free VLA Pruning Baselines in OpenVLA-OFT

本文件记录当前在 `openvla-oft/causal_pruning` 中复现的 training-free VLA token pruning / caching baselines。目标是将不同论文方法统一接入我们现有的 OpenVLA-OFT HTTP policy server，后续可在 LIBERO 上用同一套在线评测框架比较成功率、延迟、FLOPs 和保留 token 数。

## 代码入口

- Selector 实现：
  - `causal_pruning/common/training_free_selectors.py`
  - `causal_pruning/common/vla_iap_selector.py`
- Server 接入：
  - `causal_pruning/common/server_pruning_policy.py`
- 通用 4 卡在线评测脚本：
  - `causal_pruning/scripts/run_training_free_baseline_online_eval_4gpu.sh`
- VLA-IAP 单独脚本：
  - `causal_pruning/scripts/run_vla_iap_online_eval_4gpu.sh`

## 已接入方法

### FastV

已有实现：

- `causal_pruning/common/fastv.py`
- `causal_pruning/common/server_fastv_pruning_policy.py`
- `causal_pruning/scripts/run_fastv_online_eval_4gpu.sh`

FastV 是官方开源方法，已有 OpenVLA-OFT 适配和在线测评脚本。

### VLA-IAP

实现方式：按论文方法级复现。

核心逻辑：

- `Semantic prior`: visual token 与 instruction embedding 相似度。
- `Motion prior`: 相邻帧差分 + EMA 历史。
- `Geometric prior`: Sobel-like edge energy。
- `IoU dynamic strategy`: semantic mask 与 motion mask IoU 低时保守，高时聚焦 `S ∪ M`。

启动：

```bash
METHOD=vla_iap \
SELECTION_POLICY=vla_iap \
GPU_IDS="4 5 6 7" \
PRUNE_RATES="0.3 0.5 0.7 0.9" \
nohup bash causal_pruning/scripts/run_training_free_baseline_online_eval_4gpu.sh \
  > outputs/vla_iap_openvla_oft_online_eval/nohup.log 2>&1 &
```

### VLA-Pruner

官方仓库已在本地：

```text
../VLA-Pruner
origin: https://github.com/MINT-SJTU/VLA-Pruner.git
```

官方代码目前主要提供 OpenVLA 路径；我们在 OpenVLA-OFT server 内按方法级复现：

- dual-objective importance:
  - semantic/prefill proxy
  - temporally smoothed action-attention proxy
- min-redundancy / MMR-style filtering
- fixed-budget real token deletion before LLM

实现入口：

```text
METHOD=vla_pruner
SELECTION_POLICY=vla_pruner
```

启动：

```bash
METHOD=vla_pruner \
SELECTION_POLICY=vla_pruner \
GPU_IDS="4 5 6 7" \
PRUNE_RATES="0.3 0.5 0.7 0.9" \
nohup bash causal_pruning/scripts/run_training_free_baseline_online_eval_4gpu.sh \
  > outputs/vla_pruner_openvla_oft_online_eval/nohup.log 2>&1 &
```

说明：原论文 VLA-Pruner 在 Transformer 第 `K=3` 层后剪 token，并使用历史 action-to-vision attention。我们当前统一框架是在 LLM 前剪 token，因此使用 projected token 与 instruction 的 semantic proxy 以及历史 proxy score 做 training-free 近似。该版本适合与我们“LLM 前真实 token 删除”的方法在同一接口中比较。

### VLA-Cache

官方仓库已在本地：

```text
../vla-cache
origin: https://github.com/siyuhsu/vla-cache.git
```

官方 OpenVLA-OFT 版本需要修改 transformers DynamicCache 和 Llama forward。为了不破坏当前环境，本项目先实现一个同思想的 pre-LLM pruning variant：

- 检测相邻帧中 feature similarity 高的 static tokens。
- 用 semantic task relevance 保护任务相关 token。
- 将 static 且非 task-relevant token 作为低优先级 token。
- 在固定总预算 `K` 下真实删除 token。

实现入口：

```text
METHOD=vla_cache_prune
SELECTION_POLICY=vla_cache_prune
```

启动：

```bash
METHOD=vla_cache_prune \
SELECTION_POLICY=vla_cache_prune \
GPU_IDS="4 5 6 7" \
PRUNE_RATES="0.3 0.5 0.7 0.9" \
nohup bash causal_pruning/scripts/run_training_free_baseline_online_eval_4gpu.sh \
  > outputs/vla_cache_prune_openvla_oft_online_eval/nohup.log 2>&1 &
```

说明：这不是 KV-cache reuse 的完全内核复现，而是为了在我们当前统一 pruning 框架下比较 VLA-Cache 的 static-token / task-relevance selection 思想。

### SpecPrune-VLA

当前没有在本地发现官方源码仓库，因此按论文指定机制做方法级复现。

核心逻辑：

- global history: 用历史 semantic score EMA 表示跨步稳定的 global attention。
- local evidence: 当前帧 semantic relevance。
- dynamic token protection: 当前 token 与上一帧 feature similarity 低，说明更动态，应提高优先级。
- geometry prior: 边缘/结构 token 小比例加权。
- action-aware controller: 用 proprio/state 变化估计当前动作阶段，动态调节 global/local/dynamic 权重。
- optional min-redundancy filtering。

实现入口：

```text
METHOD=specprune_vla
SELECTION_POLICY=specprune_vla
```

启动：

```bash
METHOD=specprune_vla \
SELECTION_POLICY=specprune_vla \
GPU_IDS="4 5 6 7" \
PRUNE_RATES="0.3 0.5 0.7 0.9" \
nohup bash causal_pruning/scripts/run_training_free_baseline_online_eval_4gpu.sh \
  > outputs/specprune_vla_openvla_oft_online_eval/nohup.log 2>&1 &
```

## 重要口径

这些 baseline 都被适配成：

```text
prepare image/token features -> training-free selector -> fixed K mask -> real visual-token deletion -> LLM/action head
```

因此它们和我们的方法在当前 server 中具有相同的 token 删除位置和成功率测评口径。需要注意的是，VLA-Cache 官方方法本质是 KV reuse，VLA-Pruner / SpecPrune 原论文包含层内剪枝或 layer-wise 策略；这里为了公平接入我们已有 OpenVLA-OFT server，先实现为 LLM 前 token selection 版本。

## 已验证

- Python 语法检查通过。
- Bash 脚本语法检查通过。
- fake tensor selector smoke test 通过。
- prune70 / keep30 下三种新增 selector 均严格返回 154 个视觉 token，与当前 OpenVLA-OFT 固定预算一致。
