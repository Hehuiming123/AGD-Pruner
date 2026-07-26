# AGD-Pruner for OpenVLA-OFT

This folder is based on the official OpenVLA-OFT repository: `https://github.com/moojink/openvla-oft`.

AGD-Pruner additions are isolated under:

```text
agd_pruner/
  agd_core/                 # backbone-agnostic labels, ranker, and selector
  agd_openvla_oft/          # OpenVLA-OFT adapter and evaluation entry
  implementation_openvla/   # experiment implementation used for the paper
  weights/ranker_10k.pt     # released 10K-frame ranker
scripts/agd_pruner/         # reproducible launch scripts
```

## Checkpoints and Data

Download OpenVLA-OFT checkpoints following the official README. The paper uses LIBERO-finetuned checkpoints such as:

```text
moojink/openvla-7b-oft-finetuned-libero-spatial
moojink/openvla-7b-oft-finetuned-libero-object
moojink/openvla-7b-oft-finetuned-libero-goal
moojink/openvla-7b-oft-finetuned-libero-10
```

For offline labels, prepare the modified LIBERO-RLDS demonstrations from: `https://huggingface.co/datasets/openvla/modified_libero_rlds`.

Use repository-relative paths:

```text
checkpoints/openvla_oft/
data/modified_libero_rlds/
outputs/agd_pruner/
```

## Offline Labels

```bash
cd openvla-oft
CHECKPOINT=checkpoints/openvla_oft/libero_all \
DATA_ROOT=data/modified_libero_rlds \
NUM_FRAMES=10000 \
bash scripts/agd_pruner/generate_labels.sh
```

## Ranker Training

```bash
cd openvla-oft
bash scripts/agd_pruner/train_ranker.sh
```

The default configuration uses a 3-layer MLP, hidden size 512, batch size 64, learning rate `5e-5`, pairwise ranking loss, and 1,024 token pairs per frame.

## Pruned Evaluation

```bash
cd openvla-oft
PRUNE_RATE=0.70 \
RANKER=agd_pruner/weights/ranker_10k.pt \
bash scripts/agd_pruner/run_pruned_eval.sh
```

For two-view LIBERO observations, AGD-Pruner applies ranker scoring, spatial redundancy reduction, view-adaptive allocation, and physical token gathering.
