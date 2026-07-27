# Training-Free VLA Pruning Baselines

This note records how training-free pruning and caching baselines are adapted to the OpenVLA-OFT evaluation interface. The purpose is to compare different token-selection criteria under the same rollout client, token budget, latency scope, and physical token-deletion location.

## Shared Interface

All adapted baselines follow the same high-level path:

```text
image and token features -> selector -> fixed-budget keep mask -> physical visual-token gathering -> VLA backbone and action head
```

This makes success rate, FLOPs, latency, and retained-token count comparable with AGD-Pruner. When an original method requires layer-wise pruning or KV-cache reuse that is not directly available in the OpenVLA-OFT server, the implementation uses a documented pre-LLM proxy and reports it as such.

## Implemented Baselines

### FastV

FastV uses attention-based visual-token scoring. The adapter exposes a compatible selector and rollout entry while preserving the same pruning budget used by AGD-Pruner.

### VLA-IAP

VLA-IAP is reproduced as an interaction-aware training-free selector with semantic, motion, and geometric priors. The selector returns a fixed-budget keep mask before the LLM forward pass.

### VLA-Pruner

The adapter implements a pre-LLM proxy based on semantic relevance, historical action-to-vision cues when available, and redundancy-aware filtering. This proxy is used only for matched-budget comparison in the shared OpenVLA-OFT server.

### VLA-Cache

The adapter implements a pruning-style approximation of static-token and task-relevance selection. Full KV-cache reuse requires model-internal cache changes, so this proxy is documented separately from the original cache-reuse mechanism.

### SpecPrune-VLA

SpecPrune-VLA is adapted through action-context, feature-similarity, and geometry-driven scoring before token gathering. Layer-wise shape reduction is not silently substituted when unsupported.

## Reproduction Notes

- Each baseline must keep the requested token budget exactly.
- Each baseline uses the same rollout protocol and timing measurement as AGD-Pruner.
- If a method uses a proxy implementation, result tables and scripts should label it with the corresponding adapted method name.
- The shared server path avoids comparing methods under different pruning locations or different environment settings.
