# VLA-IAP Style Training-Free Pruning

This document summarizes the VLA-IAP style selector used as a training-free baseline in OpenVLA-OFT experiments. It is included for matched-budget comparison and does not use AGD gradient labels or ranker training.

## Selector Signals

The selector combines three lightweight priors:

- `Semantic prior`: cosine similarity between projected visual tokens and the instruction feature.
- `Motion prior`: short-term image difference with exponential moving average smoothing.
- `Geometric prior`: edge energy pooled to the visual-token grid.

An IoU-based rule adjusts the balance between semantic and motion masks. Low overlap favors conservative selection, while high overlap favors interaction-focused tokens. The final keep mask is resized to the requested fixed budget so that pruning ratios are comparable with AGD-Pruner.

## Code Entry Points

```text
common/vla_iap_selector.py
common/server_pruning_policy.py
scripts/run_vla_iap_online_eval_4gpu.sh
```

## Default Parameters

```text
IAP_SEMANTIC_TOP_RATIO=0.35
IAP_MOTION_TOP_RATIO=0.35
IAP_GEOMETRIC_TOP_RATIO=0.20
IAP_IOU_THRESHOLD=0.20
IAP_MOTION_DECAY=0.80
IAP_MIN_VIEW_SHARE=0.15
IAP_MAX_VIEW_SHARE=0.85
```

The view-share bounds are a lightweight guard for two-view OpenVLA-OFT inputs. They prevent either view from being fully removed by the training-free priors.

## Example

```bash
METHOD=vla_iap \
SELECTION_POLICY=vla_iap \
PRUNE_RATE=0.7 \
GPU_ID=0 \
PORT=19180 \
bash scripts/start_pruning_policy_server.sh
```

This baseline is meant to test whether handcrafted semantic, motion, and geometry priors can match action-gradient-distilled token ranking under the same visual-token budget.
