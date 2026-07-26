# Mirrored Ranker Checkpoints

This directory mirrors the three lightweight 10K-frame ranker checkpoints. The same files are embedded in the corresponding official-code folders:

| File | Backbone |
| --- | --- |
| `openvla_oft_ranker_10k.pt` | OpenVLA-OFT on LIBERO |
| `pi05_ranker_10k.pt` | PI0.5/OpenPI on LIBERO |
| `cogact_ranker_10k.pt` | CogACT on SIMPLER |

Embedded copies:

```text
openvla-oft/agd_pruner/weights/ranker_10k.pt
pi/agd_pruner/weights/ranker_10k.pt
cogact/agd_pruner/weights/ranker_10k.pt
```

The files contain only lightweight ranker parameters and minimal public config metadata. They intentionally exclude VLA checkpoints, datasets, optimizer states, logs, generated labels, and local training paths.
