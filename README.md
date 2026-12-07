# HW3 iteration 03 follow-up — self-contained add-on

Unzip into the existing `/Users/mohit/LLM-from-scratch-HW3` project. This is not another training sweep. It uses trained adapters already present in the local project, not the small evidence ZIP, which excludes weight files.

**What each iteration represents**

- Iteration 1: Original HW3 experiments covering Tasks 1–5.
- Iteration 2: Initial statistical analysis, corrections, and revised report.
- Iteration 3: Additional paired benchmarks and 50-prompt generation-quality analysis.

**One command after extraction (environment already activated):**

```bash
cd /Users/mohit/LLM-from-scratch-HW3
/usr/bin/caffeinate -i python scripts/hw3_iteration_03_followup.py
```

On successful completion it creates `HW3_Iteration_03_Evidence.zip` in the HW3 project directory. Upload that archive for report updates. It keeps completed per-model benchmark results and per-prompt generation outputs so an interrupted run can be restarted with the same command.

## What it does

1. Evaluates the SFT base model and all six saved LoRA adapters on ARC-Easy, ARC-Challenge, and HellaSwag with **300 items per task, zero-shot**, through `lm_eval --log_samples`; sample-level matched items are used to compute exact McNemar p-values and paired standard errors. It checks that `doc_id` and `doc_hash` agree before pairing results. Existing Task 1 summaries are not altered.
2. Selects 50 prompts from the professor's deterministically reserved Alpaca validation block (first 500 shuffled indices, seed 0), disjoint from the SFT training-index block. It generates greedy answers with a fixed 64-token cap for the base model, a prespecified **rank-16/seed-1337** SFT adapter, the Instruct base, and the three DPO beta adapters. Measures EOS termination, mean generated length, and repeated token 4-gram rate. This is a **proxy analysis**, not human-judged response quality.
3. Optional `--include-dpo-correction`: independently re-evaluates each DPO adapter with batch size 1 to remove the original equal-batch weighting artifact. It does not modify upstream files or retrain the model.
4. Creates a zipped evidence package; all outputs are in `outputs/iteration_03_followup/` and will not overwrite existing metrics.

## Restrictions and notes

- The M4 Air must remain plugged in with its lid open. This inference sweep can still be expensive; use `--dry-run` to preview without downloading or running models.
- A missing SFT/DPO adapter folder is a hard error; no weights or checkpoints are recreated by this script.
- For HellaSwag and ARC the `acc_norm` metric is paired by example; any item ID/hash mismatch stops the analysis rather than producing spurious McNemar results.
- Results are exploratory and use the same deterministic benchmark prompts and 50 held-out Alpaca prompts.
- Saving prompt and response text in the evidence ZIP is intentional. Inspect before sharing publicly.
- Do not change the 64-token generation cap between interrupted runs; for a different cap, move the previous `outputs/iteration_03_followup/quality_50` directory out of the way and rerun.
- Python version and packages should match the working HW3 environment (`torch`, `peft`, `transformers`, `datasets`, `lm_eval`, `nanolm`).

For the remaining report revisions, model-card shot counts should be verified against each model's original card and referenced explicitly. This add-on addresses the two biggest missing experiment groups before the report is finalized.
