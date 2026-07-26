# AGD-Pruner for CogACT

This folder is based on the official CogACT repository: `https://github.com/microsoft/CogACT`.

AGD-Pruner additions are isolated under:

```text
agd_pruner/
  agd_core/                # backbone-agnostic labels, ranker, and selector
  agd_cogact/              # CogACT adapter and evaluation entry
  implementation_cogact/   # experiment implementation used for the paper
  weights/ranker_10k.pt    # released 10K-frame ranker
scripts/agd_pruner/        # reproducible launch scripts
```

## Checkpoints and Data

Download CogACT-Base from Hugging Face: `https://huggingface.co/CogACT/CogACT-Base`.

The SIMPLER-aligned offline labels use the `fractal20220817_data` task families described in the paper. Use repository-relative paths:

```text
checkpoints/CogACT-Base/
data/fractal20220817_data/
outputs/agd_pruner/
```

## Offline Labels

```bash
cd cogact
CHECKPOINT=checkpoints/CogACT-Base \
DATA_ROOT=data/fractal20220817_data \
NUM_FRAMES=10000 \
bash scripts/agd_pruner/generate_labels.sh
```

## Ranker Training

```bash
cd cogact
bash scripts/agd_pruner/train_ranker.sh
```

CogACT uses a single RGB view. The default selector therefore omits view-adaptive allocation and applies spatially regularized global Top-K.

## Pruned Evaluation

```bash
cd cogact
PRUNE_RATE=0.70 \
RANKER=agd_pruner/weights/ranker_10k.pt \
bash scripts/agd_pruner/run_pruned_eval.sh
```
