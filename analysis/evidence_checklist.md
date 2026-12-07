# HW3 evidence inventory (auto-generated; not a completed report)

Nothing below substitutes for checked model-card comparisons or qualitative sample assessment.

## Experiment counts

- bpb: 3 completed metrics files
- sft: 6 completed metrics files
- dpo: 3 completed metrics files
- benchmark results: 214 task/metric rows

## Required report claims to check manually

1. Compare 3 model cards only for the *same* benchmark, shots, scoring and thinking/template choices.
2. Explain near/below chance using actual sample sizes, choice counts and SE; do not rank models on noise.
3. Inspect `outputs/scoring_audit/summary.json` and per-question flip CSV; verify prompt comparability to lm_eval.
4. For SFT: report held-out before/after losses, matched-prompt samples, and the ARC alignment tax with adapters.
5. For DPO: report reward accuracy, margin, and same-prompt qualitative before/after differences.
6. For architecture: report config-derived component counts and 32k/262k KV memory, including excluded linear state.
7. Explain what SFT/DPO did *not* change; avoid unsupported causal claims.
