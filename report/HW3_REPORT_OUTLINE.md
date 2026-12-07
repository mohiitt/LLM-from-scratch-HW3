# HW3 - Working with modern LLMs (Part 3)

**Status:** Report outline only. No experiment has run. Never fill a number without a result file.

## Abstract
[Write after all experiments and controls complete.]

## Hardware, software, and provenance
- Machine: [enter Mac model / RAM]
- Python / torch / transformers / lm_eval / peft versions: [run `doctor`]
- Instructor code revision, clean/dirty state: [record]
- HW3 Git commit: [enter]
- Paths and datasets: [enter]
- Time for each phase: [from run metrics; inference wall times separately]

## Task 1 - Small models (3 or more, <=0.8B)
- Models, sizes, IDs, exact revisions, FineWeb evaluation setup and validation bytes.
- One table: model, FineWeb bpb, ARC-Easy, ARC-Challenge, HellaSwag, MMLU, GSM8K, n, SE, nominal chance.
- One figure: benchmark_with_chance_and_se.png.
- Model-card comparison: exact matching benchmark, few-shot, likelihood-vs-generation, chat template, thinking mode.
- Do not compare bpb and benchmark accuracy as if they have identical denominators.

## Task 2 - Scoring rule cross-check
- Record instructor `nanolm.benchmarks crosscheck` and `python -m lm_eval` commands (same model, 300 examples).
- Compare raw acc and character-normalized acc against harness matching metric, within sample precision.
- Count character-normalized-to-token-normalized prediction flips using per-question table, and show examples.
- Explain how character length vs token count changes preference for long/short candidate answers.

## Task 3 - Instruction tuning / SFT
- Choose and justify LoRA rank 4/16/64 with two seeds per setting.
- Held-out answer loss before/after for every run and mean +/- sample SD per rank.
- Provide before/after output for EXACT same prompts, include mistaken answers and changes in stopping.
- Alignment tax: evaluate the SAME base and LoRA adapter using matched task1 benchmark options.

## Task 4 - Preference tuning / DPO
- Three beta arms (0.05/0.1/0.5); same base/dataset/seeds/steps for a controlled sweep.
- Held-out reward accuracy and reward margin plots.
- Qualitative examples from before/after samples for same prompts.
- Distinguish DPO preference margin from independent human preference judgments.

## Task 5 - Architecture and KV cache
- Include model IDs and exact config revision/hash.
- Parameter component estimates from config (embedding, MLP, full-attention projections, norms); explain unknown linear-attention components.
- Hybrid model's total full-attention KV bytes at 32k/262k with dtype/batch assumptions.
- Compare to real similarly sized full-attention model AND same-dimension all-full counterfactual.
- State recurrent linear-state and vision parameters excluded where applicable.

## Required answers
1. Which benchmarks are near/below chance for these small models; how does SE restrict comparisons?
2. What did SFT and DPO change, and what did they leave unchanged? Cite measured deltas and matched-prompt outputs.
3. Why do hybrid-attention models exist? Give numerical 32k and 262k memory comparisons, and quality tradeoffs.

## Limitations
- Limit truncation affects confidence, some ARC tasks have non-constant choice counts.
- Benchmark scores depend on exact prompt/scoring and dataset version.
- Two SFT seeds are descriptive, not broad statistical significance; no fictitious p-values.
- DPO beta sweep is a single-seed design unless additional runs are performed.
- GPU cache estimates are analytical, not measured peak allocations.

## References
- Instructor HW3 requirements: https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md#hw-3--working-with-modern-llms-part-3
- Model cards: [add exact URLs]
