# PI0.5 AGD-Pruner Workflow

This directory contains the PI0.5/OpenPI implementation used for AGD-Pruner experiments.

The implementation keeps the official OpenPI checkout untouched and adds pruning adapters here:

- `schema.py`: shared method names, pruning positions, paths, and configs.
- `token_selectors.py`: AGD ranker selector, guarded selection logic, and baseline pre-LLM selectors.
- `openpi_adapter.py`: PI0.5 prefix pruning hook before the Flow-Matching prefix KV cache.
- `offline_mse.py`: resumable offline MSE plan/runner.
- `orchestrator.py`: ordered pre-online workflow runner with per-stage logs and failure barriers.

Method position policy:

- `VLA-IAP`, `VLA-ADP`, `SpecPrune-VLA`, `AGD-Pruner`: pre-LLM.
- `FastV`, `VLA-Pruner`: both pre-LLM proxy and in-layer adapter entries are defined.
- `VLA-Cache`: both pre-LLM proxy and true KV-cache adapter entries are defined.

The in-layer and true KV-cache entries do not silently fall back to pre-LLM pruning. If an adapter is not wired, the code raises an explicit error so latency experiments cannot report the wrong implementation.
