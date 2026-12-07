# Architecture and KV cache audit

All estimates assume batch=1 and 2 bytes per element.

## Qwen/Qwen3.5-2B

Text layers: 24; full attention: 6; linear attention: 18.

Known components (parameter estimates, not total):

- token_embedding: 508,559,360
- lm_head_untied: 0
- gated_mlp_per_layer: 37,748,736
- gated_mlp_all_layers: 905,969,664
- full_attention_projections_per_layer: 10,485,760
- full_attention_projections_all_full_layers: 62,914,560
- rmsnorm_scales_approx: 100,352
- known_components_lower_bound_not_exact_total: 1,477,543,936

Full-attention KV-cache contribution:

- 32,768 tokens: 0.375 GiB; all-full counterfactual for same dimensions 1.500 GiB
- 262,144 tokens: 3.000 GiB; all-full counterfactual for same dimensions 12.000 GiB

Caveats:
- KV values count only conventional full-attention K and V, batch=1, no beam search, no cache quantization.
- Linear-attention recurrent state and convolution state are excluded from hybrid KV estimates.
- Known-components parameter tally excludes implementation-specific linear-attention blocks, gates, conv, biases, MTP and multimodal vision; do not present as exact total.
- Config-derived values are theoretical, not peak allocated GPU memory.

## Qwen/Qwen2.5-1.5B

Text layers: 28; full attention: 28; linear attention: 0.

Known components (parameter estimates, not total):

- token_embedding: 233,373,696
- lm_head_untied: 0
- gated_mlp_per_layer: 41,287,680
- gated_mlp_all_layers: 1,156,055,040
- full_attention_projections_per_layer: 5,505,024
- full_attention_projections_all_full_layers: 154,140,672
- rmsnorm_scales_approx: 87,552
- known_components_lower_bound_not_exact_total: 1,543,656,960

Full-attention KV-cache contribution:

- 32,768 tokens: 0.875 GiB; all-full counterfactual for same dimensions 0.875 GiB
- 262,144 tokens: 7.000 GiB; all-full counterfactual for same dimensions 7.000 GiB

Caveats:
- KV values count only conventional full-attention K and V, batch=1, no beam search, no cache quantization.
- Linear-attention recurrent state and convolution state are excluded from hybrid KV estimates.
- Known-components parameter tally excludes implementation-specific linear-attention blocks, gates, conv, biases, MTP and multimodal vision; do not present as exact total.
- Config-derived values are theoretical, not peak allocated GPU memory.
