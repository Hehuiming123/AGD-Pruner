# OpenVLA-OFT AGD-Pruner Implementation

This directory contains the OpenVLA-OFT implementation used for AGD-Pruner experiments. It keeps the official OpenVLA-OFT code as the base model and adds a separate pruning pipeline for offline sensitivity labels, ranker training, and pruned evaluation.

## Method Scope

The OpenVLA-OFT adapter follows the paper setting:

- Self-Action Sensitivity uses `J_self = ||a_pred||^2`.
- Expert-Residual Sensitivity uses `J_residual = ||a_pred - a_expert||^2`.
- Fused sensitivity labels apply within-frame rank normalization and the paper's default fusion weight.
- Gradients are taken with respect to projected visual tokens after the vision backbone and projector.
- Pruned inference physically gathers retained visual tokens before the language model and action head.

The ranker learns relative token ordering with pairwise ranking loss. It does not regress actions and does not update the frozen VLA policy.

## Directory Layout

```text
common/                 Shared OpenVLA-OFT AGD implementation
v1_self_action/         Self-Action Sensitivity entry points
v2_expert_residual/     Expert-Residual Sensitivity entry points
scripts/                Launchers for labels, ranker training, and evaluation
docs/                   Notes for baseline reproduction and evaluation adapters
```

## Main Entry Points

```text
generate_labels.py          Offline gradient-sensitivity label generation
eval_oracle_mse.py          Offline token-removal MSE analysis
visualize_labels.py         Label and mask visualization
extract_feature_cache.py    Frozen feature cache for ranker training
train_gate_cached.py        Pairwise ranker training from cached features
server_pruning_policy.py    HTTP policy server for pruned inference
eval_libero_http.py         LIBERO rollout client
summarize_*.py              Result summarizers
```

## Checkpoints and Data

Use the official OpenVLA-OFT LIBERO checkpoints and the modified LIBERO-RLDS demonstrations described in the top-level README. Place them under repository-relative paths such as:

```text
checkpoints/openvla_oft/
data/modified_libero_rlds/
outputs/agd_pruner/
```

All scripts accept command-line arguments or environment variables for changing these paths.

## Typical Workflow

```bash
python common/generate_labels.py \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --output_dir outputs/agd_pruner/labels \
  --num_frames 10000

python common/extract_feature_cache.py \
  --label_dir outputs/agd_pruner/labels \
  --output_dir outputs/agd_pruner/feature_cache

python common/train_gate_cached.py \
  --cache_dir outputs/agd_pruner/feature_cache \
  --output_dir outputs/agd_pruner/ranker \
  --loss pairwise \
  --hidden_dim 512 \
  --batch_size 64 \
  --lr 5e-5
```

For rollout evaluation, use the scripts under `scripts/` or the top-level AGD launchers. The default LIBERO setup uses two views with 512 projected visual tokens. AGD-Pruner applies ranker prediction, spatial redundancy reduction, view-adaptive allocation, and physical token gathering.

## Baseline Notes

Training-free baselines are implemented through the same pre-LLM visual-token deletion interface when their official implementation does not expose a directly compatible OpenVLA-OFT path. This keeps the rollout protocol, token budget, and timing scope aligned across methods.
