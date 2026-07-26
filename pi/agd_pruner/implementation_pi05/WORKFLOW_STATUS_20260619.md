# PI0.5 Migration Status

## Completed

- Copied the existing OpenPI checkout into `pi`.
- Verified the StarVLA-local OpenPI import path with the existing PI0.5 environment:
  - Python: `python`
  - JAX: `0.5.3`
  - OpenPI import: `pi/src/openpi/__init__.py`
  - Config: `pi05_libero`
  - PI0.5 LIBERO action horizon: `10`
  - PI0.5 action dim: `32`
  - Max token length: `200`
- Verified local assets/cache:
  - `assets/pi05_libero/physical-intelligence/libero/norm_stats.json`
  - `checkpoints/pi05_base/params`
- Added StarVLA-side PI0.5 pruning code:
  - `schema.py`
  - `token_selectors.py`
  - `openpi_adapter.py`
  - `layer_kv_adapters.py`
  - `policy.py`
  - `server_pi05_pruning_policy.py`
  - `smoke_adapters.py`
  - `offline_mse.py`
  - `orchestrator.py`
- Added ordered workflow scripts under `scripts-sh/pi05_pruning/`.
- Generated the current pre-online workflow manifests in:
  - `../outputs/pi05_pruning/preonline_20260619`

## Implemented Adapter Semantics

- Ours V1 Gate: pre-LLM prefix visual-token pruning.
- Ours V3Mix + guarded protection: pre-LLM prefix visual-token pruning with bounded view budget and conservative semantic/spatial repair.
- Ours V3Mix + RiskHead: config path is defined; RiskHead checkpoint is part of the selected-weight workflow.
- VLA-IAP / VLA-ADP / SpecPrune-VLA: pre-LLM proxy selector entries are defined.
- FastV / VLA-Pruner:
  - pre-LLM proxy entries are defined.
  - layer-pruning entries are defined as explicit shape-preserving masked layer-pruning plans:
    - `fastv_layer` defaults to layer 3.
    - `vla_pruner_layer` defaults to layer 9.
    - The metadata marks `shape_reducing=false` because OpenPI PI0.5 uses `flax.linen.scan`, whose carry shape cannot shrink mid-scan without an unrolled Gemma module.
- VLA-Cache:
  - pre-LLM proxy entry is defined.
  - true KV-cache pruning entry is implemented:
    - the original full-prefix PI0.5 KV cache is built first;
    - the per-layer K/V tensors are sliced on the prefix time axis;
    - Flow-Matching suffix decoding attends only to the compressed KV cache.

## Important Guardrail

Layer-pruning and true KV-cache methods must not silently fall back to pre-LLM pruning. The PI0.5 selector registry separates:

- `fastv_prellm` vs `fastv_layer`
- `vla_pruner_prellm` vs `vla_pruner_layer`
- `vla_cache_prellm` vs `vla_cache_kv`

If a future shape-reducing layer adapter is required for latency reporting, it must replace the current scan-backed layer plan with an unrolled Gemma module. The current code does not mislabel that path: layer metadata records `shape_reducing=false`.

## Adapter Smoke Results

Command:

```bash
PYTHONPATH=pi/src:.. \
  python \
  code_for_analysis/pi05_pruning/smoke_adapters.py
```

Validated:

- `vla_iap`, `vla_adp`, `specprune_vla`: pre-LLM.
- `vla_pruner_prellm` and `vla_pruner_layer`: both registered separately.
- `fastv_prellm` and `fastv_layer`: both registered separately.
- `vla_cache_prellm` and `vla_cache_kv`: both registered separately.
- At prune rate 70%, each selector kept 38 / 128 visual tokens in the synthetic PI0.5 smoke input.
- KV-cache smoke compressed a synthetic cache from `[18, 1, 150, 1, 256]` to `[18, 1, 60, 1, 256]`.

## Next Heavy Stages

These are intentionally not launched yet:

1. Official PI0.5 server/model-load smoke on one idle GPU.
2. V1 label generation.
3. V2 expert-residual label generation.
4. V3Mix label construction from real V1/V2 labels.
5. Feature cache construction.
6. Offline 512-sample MSE comparison.
7. Four-run Gate sweep and selection.
8. Risk-row cache construction.
9. Four-run RiskHead sweep and selection.
10. Full online LIBERO evaluation at 30/50/70/90 pruning.
