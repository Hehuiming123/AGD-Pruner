# Compact Result Tables

## Main Simulation Results

| Backbone and Benchmark | Pruning Ratio | Main Result |
| --- | ---: | --- |
| OpenVLA-OFT, LIBERO | 70% | 95.2% average success, 1.56x speedup |
| PI0.5, LIBERO | 70% | 96.2% average success, 1.30x speedup |
| CogACT, SIMPLER Visual Matching | 70% | 81.4% average success, 1.30x speedup |
| CogACT, SIMPLER Variant Aggregation | 70% | 63.0% average success, 1.32x speedup |

## Default Hyperparameters

| Parameter | Value |
| --- | ---: |
| Fusion weight `alpha` | 1.0 |
| Pairwise margin `m` | 0.1 |
| Spatial redundancy weight `lambda_sp` | 0.1 |
| View allocation bounds | `(0.35, 0.65)` |
| Ranker hidden dimension | 512 |
| Ranker learning rate | `5e-5` |
| Ranker batch size | 64 |
| Offline label scale | 10K frames |

## Notes

FLOPs use theoretical Transformer computation under a shared sequence-length convention. Latency is measured separately with explicit accelerator synchronization.
