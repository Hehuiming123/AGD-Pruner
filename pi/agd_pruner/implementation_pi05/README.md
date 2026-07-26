# PI0.5 pruning workflow

This directory contains the StarVLA-side PI0.5/OpenPI migration of the action-causal pruning idea.

The current migration keeps the official OpenPI checkout in `openpi/` untouched and adds adapters here:

- `schema.py`: shared method names, pruning positions, paths, and configs.
- `token_selectors.py`: V1/Mix Gate selector, guarded selector logic, and baseline pre-LLM selectors.
- `openpi_adapter.py`: PI0.5 prefix pruning hook before the Flow-Matching prefix KV cache.
- `offline_mse.py`: resumable offline MSE plan/runner.
- `orchestrator.py`: ordered pre-online workflow runner with per-stage logs and failure barriers.

Method position policy:

- `VLA-IAP`, `VLA-ADP`, `SpecPrune-VLA`, `Ours`: pre-LLM.
- `FastV`, `VLA-Pruner`: both pre-LLM proxy and in-layer adapter entries are defined.
- `VLA-Cache`: both pre-LLM proxy and true KV-cache adapter entries are defined.

The in-layer and true KV-cache entries intentionally do not silently fall back to pre-LLM. If their adapter is not wired, the code raises an explicit error so latency experiments cannot accidentally report the wrong implementation.
