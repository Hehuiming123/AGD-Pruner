# AGD-Pruner for PI0.5 / OpenPI

This folder is based on the official OpenPI repository: `https://github.com/Physical-Intelligence/openpi.git`.

AGD-Pruner additions are isolated under:

```text
agd_pruner/
  agd_core/              # backbone-agnostic labels, ranker, and selector
  agd_pi05/              # PI0.5 adapter and evaluation entry
  implementation_pi05/   # experiment implementation used for the paper
  weights/ranker_10k.pt  # released 10K-frame ranker
scripts/agd_pruner/      # reproducible launch scripts
```

## Checkpoints and Data

Follow the official OpenPI README for installation and checkpoint download. The relevant public checkpoints are hosted through OpenPI assets, including:

```text
gs://openpi-assets/checkpoints/pi05_libero
gs://openpi-assets/checkpoints/pi05_droid
gs://openpi-assets/checkpoints/pi05_base
```

For LIBERO, use the official OpenPI conversion pipeline or the pre-converted LIBERO dataset described in the OpenPI README. Use repository-relative paths:

```text
checkpoints/pi05_libero/
data/modified_libero_lerobot/
outputs/agd_pruner/
```

## Offline Labels

```bash
cd pi
CHECKPOINT=checkpoints/pi05_libero \
DATA_ROOT=data/modified_libero_lerobot \
NUM_FRAMES=10000 \
bash scripts/agd_pruner/generate_labels.sh
```

## Ranker Training

```bash
cd pi
bash scripts/agd_pruner/train_ranker.sh
```

The default configuration uses a 3-layer MLP, hidden size 512, batch size 64, learning rate `5e-5`, pairwise ranking loss, and 2,048 token pairs per frame.

## Pruned Evaluation

```bash
cd pi
PRUNE_RATE=0.70 \
RANKER=agd_pruner/weights/ranker_10k.pt \
bash scripts/agd_pruner/run_pruned_eval.sh
```

The PI0.5 implementation physically gathers retained prefix tokens for speedup. Retained visual tokens keep their original prefix position ids, and action or suffix tokens keep the full unpruned prefix offset. This avoids RoPE position drift after pruning.
