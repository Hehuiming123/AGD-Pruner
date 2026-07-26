# OpenVLA-OFT Gradient-Causal Token Pruning

This directory ports the StarVLA causal-pruning closed loop to OpenVLA-OFT.

The implementation keeps the same method logic:

- **V1 Self-action label**: `J_self = ||a_pred||^2`
- **V2 Expert-residual label**: `J_residual = ||a_pred - a_expert||^2`
- gradient is taken with respect to OpenVLA-OFT visual tokens after
`vision_backbone + projector`, before insertion into the LLM sequence.
- pruning is real token deletion, not masking or zeroing.
- Gate training uses the current StarVLA rank-only setting by default:
hard pairwise ranking or multi-keep boundary ranking, with distribution distillation disabled (`dist_weight=0.0`).

OpenVLA-OFT-specific adaptation:

- visual tokens are `projector(vision_backbone(pixel_values))`;
- with two LIBERO cameras, OpenVLA-OFT usually has `256 x 2 = 512` visual tokens;
- proprio is appended as a separate token and is never pruned;
- L1RegressionActionHead consumes 56 action-token hidden states for an 8-step action chunk.

## Directory Layout

```text
causal_pruning/
  common/                 shared OpenVLA-OFT implementation
  v1_self_action/         wrappers for J = ||a_pred||^2 labels
  v2_expert_residual/     wrappers for J = ||a_pred - a_expert||^2 labels
  scripts/                runnable bash launchers
```

The V1/V2 wrapper folders intentionally expose the same entry points:

```text
generate_labels.py          offline gradient-causal label generation
eval_oracle_mse.py          512/offline oracle and Gate-pruned action MSE
visualize_labels.py         HTML heatmap visualization
extract_feature_cache.py    frozen OpenVLA-OFT feature cache for Gate training
train_gate_cached.py        cached Gate scorer training
smoke_pruned_inference.py   one-frame true-token-deletion inference check
server_pruning_policy.py    HTTP policy server
eval_libero_http.py         LIBERO client
summarize_*.py              sweep / MSE / online eval summarizers
```

## Default Checkpoints

For online evaluation and full-label/cache generation, the code now defaults to suite-specific OpenVLA-OFT checkpoints, matching the official LIBERO eval setup:

```text
libero_spatial -> checkpoints/openvla_oft/libero_spatial
libero_object  -> checkpoints/openvla_oft/libero_object
libero_goal    -> checkpoints/openvla_oft/libero_goal
libero_10      -> checkpoints/openvla_oft/libero_10
```

You can still override this with `--pretrained_checkpoint`.

## Current V1 Closed-Loop Pipeline on GPU 4/5/6/7

The script below waits for the corrected V1 labels, builds the cached frozen OpenVLA-OFT features, trains four rank-only Gate configs, runs 512-state offline Gate MSE for the top checkpoints, selects the best Gate, and then runs full LIBERO online evaluation:

```bash
tmux new-session -d -s openvla_v1_gate_rank_pipeline \
  "./causal_pruning/scripts/run_v1_gate_rank_pipeline_4567.sh"
```

It only uses GPU `4,5,6,7` after the label stage:

- label target: `outputs/causal_pruning_v1_self_action_labels_full`
- feature cache: `outputs/causal_pruning_v1_self_action_feature_cache_full`
- Gate sweep: `outputs/causal_pruning_v1_gate_rank_sweep`
- offline Gate MSE: `outputs/causal_pruning_v1_gate_rank_offline_mse`
- online eval: `outputs/causal_pruning_v1_gate_rank_online_eval`
- pipeline log: `outputs/causal_pruning_v1_gate_rank_pipeline/pipeline.log`
- final table: `outputs/causal_pruning_v1_gate_rank_pipeline/online_comparison.md`

The online eval is `4 suites x 10 tasks x 50 rollouts`, with full baseline plus Gate pruning rates `10%, 30%, 50%, 70%`.

The four Gate configs are:

```text
hard_pairwise, lr=3e-5, dist_weight=0
hard_pairwise, lr=1e-5, dist_weight=0
multi_keep_boundary, lr=3e-5, dist_weight=0
multi_keep_boundary, lr=1e-5, dist_weight=0
```

Monitor:

```bash
tail -f ./outputs/causal_pruning_v1_gate_rank_pipeline/pipeline.log
tail -f ./outputs/causal_pruning_v1_self_action_label_logs/tmux_corrected_45.log
tail -f ./outputs/causal_pruning_v1_self_action_label_logs/tmux_corrected_67.log
```

## 1. 512 Oracle Test

V1:

```bash
cd .
conda activate openvla-oft

python causal_pruning/v1_self_action/generate_labels.py \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --max_states_per_suite 512 \
  --samples_per_episode 20 \
  --output_dir outputs/causal_pruning_v1_self_action_labels_512 \
  --overwrite

python causal_pruning/v1_self_action/eval_oracle_mse.py \
  --label_dir outputs/causal_pruning_v1_self_action_labels_512 \
  --num_states 512 \
  --keep_ratios 0.5 0.7 0.8 0.9 \
  --output_dir outputs/causal_pruning_v1_self_action_oracle_512
```

V2:

```bash
python causal_pruning/v2_expert_residual/generate_labels.py \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --max_states_per_suite 512 \
  --samples_per_episode 20 \
  --output_dir outputs/causal_pruning_v2_expert_residual_labels_512 \
  --overwrite

python causal_pruning/v2_expert_residual/eval_oracle_mse.py \
  --label_dir outputs/causal_pruning_v2_expert_residual_labels_512 \
  --num_states 512 \
  --keep_ratios 0.5 0.7 0.8 0.9 \
  --output_dir outputs/causal_pruning_v2_expert_residual_oracle_512
```

## 2. Full Labels

Parallel launchers:

```bash
bash causal_pruning/scripts/launch_v1_full_labels_parallel.sh
bash causal_pruning/scripts/launch_v2_full_labels_parallel.sh
```

Single-process equivalent:

```bash
python causal_pruning/v1_self_action/generate_labels.py \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --samples_per_episode 20 \
  --output_dir outputs/causal_pruning_v1_self_action_labels_full \
  --overwrite

python causal_pruning/v2_expert_residual/generate_labels.py \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --samples_per_episode 20 \
  --output_dir outputs/causal_pruning_v2_expert_residual_labels_full \
  --overwrite
```

## 3. Visualization

```bash
python causal_pruning/v1_self_action/visualize_labels.py \
  --label_dir outputs/causal_pruning_v1_self_action_labels_512 \
  --suite libero_spatial \
  --output_dir outputs/causal_pruning_v1_vis

python causal_pruning/v2_expert_residual/visualize_labels.py \
  --label_dir outputs/causal_pruning_v2_expert_residual_labels_512 \
  --suite libero_spatial \
  --output_dir outputs/causal_pruning_v2_vis
```

Open `outputs/causal_pruning_v*_vis/index.html`.

## 4. Feature Cache and Gate Training

Convenience scripts:

```bash
bash causal_pruning/scripts/build_v1_feature_cache.sh
bash causal_pruning/scripts/launch_v1_gate_cached_sweep_8gpu.sh

bash causal_pruning/scripts/build_v2_feature_cache.sh
bash causal_pruning/scripts/launch_v2_gate_cached_sweep_8gpu.sh
```

Manual V1 commands:

```bash
python causal_pruning/v1_self_action/extract_feature_cache.py \
  --label_dir outputs/causal_pruning_v1_self_action_labels_full \
  --output_dir outputs/causal_pruning_v1_feature_cache \
  --overwrite

python causal_pruning/v1_self_action/train_gate_cached.py \
  --cache_dir outputs/causal_pruning_v1_feature_cache \
  --output_dir outputs/causal_pruning_v1_gate \
  --run_name bs512_lr3e5_dist00_h256_do01 \
  --batch_size 512 \
  --lr 3e-5 \
  --dist_weight 0.0 \
  --hidden_dim 256 \
  --dropout 0.1 \
  --epochs 8
```

For V2, replace paths with:

```text
outputs/causal_pruning_v2_expert_residual_labels_full
outputs/causal_pruning_v2_feature_cache
outputs/causal_pruning_v2_gate
```

Summarize a sweep:

```bash
python causal_pruning/v1_self_action/summarize_gate_sweep.py \
  --gate_dir outputs/causal_pruning_v1_gate
```

## 5. Offline Gate / Oracle MSE

After a Gate checkpoint is available:

```bash
VERSION=v1 \
GATE_CHECKPOINT=outputs/causal_pruning_v1_gate/gate_v1_bs512_lr3e5_dist00_h256_do01/best.pt \
bash causal_pruning/scripts/run_gate_offline_mse_topk.sh
```

One-frame true-token-deletion smoke inference:

```bash
VERSION=v1 METHOD=gradient KEEP_RATIO=0.3 \
bash causal_pruning/scripts/run_pruned_inference_smoke.sh

VERSION=v1 METHOD=gate KEEP_RATIO=0.3 \
GATE_CHECKPOINT=outputs/causal_pruning_v1_gate/gate_v1_bs512_lr3e5_dist00_h256_do01/best.pt \
bash causal_pruning/scripts/run_pruned_inference_smoke.sh
```

## 6. Online Server/Client LIBERO Evaluation

Start server:

```bash
CUDA_VISIBLE_DEVICES=0 python causal_pruning/v1_self_action/server_pruning_policy.py \
  --suite libero_spatial \
  --method gate \
  --prune_rate 0.7 \
  --gate_checkpoint outputs/causal_pruning_v1_gate/bs512_lr3e5_dist00_h256_do01/best.pt \
  --port 18080
```

Run LIBERO client:

```bash
python causal_pruning/v1_self_action/eval_libero_http.py \
  --server http://127.0.0.1:18080 \
  --task_suite_name libero_spatial \
  --num_trials_per_task 50 \
  --output_dir outputs/causal_pruning_online_eval \
  --run_name v1_gate_prune70_spatial
```

For full baseline:

```bash
python causal_pruning/v1_self_action/server_pruning_policy.py \
  --suite libero_spatial \
  --method full \
  --prune_rate 0.0 \
  --port 18080
```

For online oracle upper bound, use `--method gradient`, but it is slow because it computes gradients online. Gate is the intended accelerated path.

Equivalent launcher scripts:

```bash
VERSION=v1 SUITE=libero_spatial METHOD=gate PRUNE_RATE=0.7 GPU_ID=0 PORT=18080 \
GATE_CHECKPOINT=outputs/causal_pruning_v1_gate/gate_v1_bs512_lr3e5_dist00_h256_do01/best.pt \
bash causal_pruning/scripts/start_pruning_policy_server.sh

VERSION=v1 SUITE=libero_spatial SERVER=http://127.0.0.1:18080 NUM_TRIALS=50 \
RUN_NAME=v1_gate_prune70_spatial \
bash causal_pruning/scripts/run_libero_http_eval.sh
```

Batch grid template:

```bash
VERSION=v1 METHOD=gate GPU_ID=0 NUM_TRIALS=50 \
PRUNE_RATES="0.1 0.3 0.5 0.7" \
SUITES="libero_spatial libero_object libero_goal libero_10" \
GATE_CHECKPOINT=outputs/causal_pruning_v1_gate/gate_v1_bs512_lr3e5_dist00_h256_do01/best.pt \
bash causal_pruning/scripts/run_online_eval_grid.sh
```

Summarize online results:

```bash
python causal_pruning/v1_self_action/summarize_online_eval.py \
  --eval_root outputs/causal_pruning_online_eval
```

## Notes

This port is intentionally isolated from the official OpenVLA-OFT code. The official files are only imported; pruning logic lives under `causal_pruning/`.
