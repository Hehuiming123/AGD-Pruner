# SpecPrune-VLA Notes for PI0.5

This note documents the PI0.5 adapter status for SpecPrune-VLA style baselines. It is kept separate from AGD-Pruner because SpecPrune-VLA requires layer-wise and action-context pruning mechanisms that differ from our prefix-token gathering path.

## Required Mechanisms

A faithful PI0.5 implementation would need:

1. visual-to-instruction attention from previous steps for global Top-K selection;
2. raw-patch or feature similarity against a velocity-selected history frame;
3. current layer-level visual-to-instruction attention for local Top-K selection; and
4. progressive in-backbone pruning with confidence or EMA importance.

PI0.5 uses a scanned Gemma execution path in the official OpenPI implementation. Mid-layer token-count reduction is therefore not available without an unrolled module that is numerically checked against the full model.

## Guardrail

The adapter does not silently report a pre-LLM proxy as a faithful layer-wise SpecPrune-VLA implementation. If a shape-reducing layer adapter is needed, it should be enabled explicitly and validated before use in latency tables.
