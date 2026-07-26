# SpecPrune-VLA on PI0.5

The previous PI0.5 `specprune_vla` pre-LLM selector is retired. It mixed a StarVLA MMR/min-redundancy routine with semantic/geometry proxies. Neither is part of SpecPrune-VLA's paper algorithm, so its rollout outputs must not be reported.

The paper requires all of the following:

1. previous-step real middle/deep visual-to-instruction attention for global
Top-K;
2. raw-patch similarity against a velocity-selected historical frame for
dynamic Top-K;
3. real current layer-1 and layer-2 visual-to-instruction attention for local
Top-K; and
4. progressive in-backbone pruning using layer confidence and EMA importance.

Items 3 and 4 require a shape-reducing unrolled Gemma execution path. The official PI0.5 `nn.scan` implementation cannot reduce token length in its carry. Until the unrolled path matches the official full model numerically, the method is fail-closed and no SpecPrune PI0.5 online result is valid.
