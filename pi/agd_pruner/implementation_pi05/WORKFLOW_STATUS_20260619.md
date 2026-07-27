# PI0.5 Adapter Workflow Notes

This note summarizes the PI0.5/OpenPI adapter used by AGD-Pruner. It is written as a reproducibility note rather than a local run log.

## Adapter Scope

The PI0.5 adapter keeps the official OpenPI model path intact and inserts pruning at the visual-prefix level:

- full policy preprocessing is performed first;
- visual prefix tokens are scored by the AGD ranker;
- retained tokens are physically gathered for shorter prefix computation;
- retained prefix tokens keep their original position ids;
- action and suffix tokens keep the full unpruned prefix offset.

This preserves RoPE coordinates while reducing the token-dependent computation.

## Implemented Components

```text
schema.py                         Shared method names and configs
token_selectors.py                Ranker, guarded selector, and baseline selectors
openpi_adapter.py                 PI0.5 prefix-pruning hook
layer_kv_adapters.py              Experimental layer/KV adapter definitions
policy.py                         Policy wrapper
server_pi05_pruning_policy.py     HTTP policy server
smoke_adapters.py                 Lightweight adapter checks
offline_mse.py                    Offline action-MSE runner
orchestrator.py                   Ordered workflow runner
```

## Method Entries

- AGD-Pruner: prefix visual-token gathering with ranker prediction, spatial redundancy reduction, and view-adaptive allocation.
- FastV and VLA-Pruner: pre-LLM proxy and separate layer-entry definitions.
- VLA-Cache: pre-LLM proxy and KV-cache entry definition.
- VLA-IAP, VLA-ADP, and SpecPrune-VLA: baseline selector entries for matched-budget comparison.

## Guardrail

Layer-pruning and KV-cache methods must not silently fall back to pre-LLM pruning. The selector registry separates proxy entries from layer or cache entries so that latency experiments cannot report a different implementation than the one executed.
