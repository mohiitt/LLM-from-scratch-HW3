# HW3 — LLM Evaluation, Fine-Tuning & Alignment

Benchmarking, FineWeb BPB, LoRA SFT, and DPO preference tuning for the professor’s [NanoLM](https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md) homework, run on an Apple M4 MacBook Air (16 GB).

| | |
|---|---|
| **Author** | Mohit Manoj Barade |
| **Platform** | Apple M4 · MPS · FP32 |
| **Base models** | SmolLM2-135M / 360M · Qwen2.5-0.5B |
| **Alignment base** | SmolLM2-135M (+ Instruct for DPO) |
| **Seeds** | `1337`, `42` (SFT) · `1337` (DPO / BPB) |

---

## Research story

| Iteration | What happened | Where it lives |
|---|---|---|
| **1** | Full Tasks 1–5: benchmarks, BPB, architecture audit, SFT, DPO | `report/HW3_Iteration_01_Report.docx` · `outputs/{bpb,sft,dpo,benchmarks}/` |
| **2** | Statistical corrections, scoring audit, revised write-up | `report/HW3_Iteration_02_Report.docx` · `outputs/scoring_audit/` · `analysis/` |
| **3** | Paired McNemar benchmarks + 50-prompt generation-quality proxies | `outputs/iteration_03_followup/` · `scripts/hw3_iteration_03_followup.py` |

**Submission report:** [`report/019130137-LLM-FROM-SCRATCH-HW3 REPORT.docx`](report/019130137-LLM-FROM-SCRATCH-HW3%20REPORT.docx) · [PDF](report/019130137-LLM-FROM-SCRATCH-HW3%20REPORT.pdf)

---

## Results

Source tables: [`analysis/finetune_runs.csv`](analysis/finetune_runs.csv) · [`analysis/benchmark_results.csv`](analysis/benchmark_results.csv) · [`outputs/iteration_03_followup/`](outputs/iteration_03_followup/) · plots in [`analysis/`](analysis/)

### FineWeb validation BPB (seed 1337, 200 docs)

Lower is better.

| Model | Params | Val BPB |
|---|---:|---:|
| SmolLM2-360M | 362M | **0.9279** |
| Qwen2.5-0.5B | 494M | 0.9511 |
| SmolLM2-135M | 135M | 1.0098 |

### Zero-shot knowledge benchmarks (`acc_norm`, *n* ≈ 300; MMLU `acc`)

| Model | ARC-Easy | ARC-Challenge | HellaSwag | MMLU |
|---|---:|---:|---:|---:|
| SmolLM2-135M | 0.553 ± 0.029 | 0.277 ± 0.026 | 0.437 ± 0.029 | 0.243 ± 0.004 |
| SmolLM2-360M | **0.663 ± 0.027** | **0.363 ± 0.028** | **0.553 ± 0.029** | 0.262 ± 0.004 |
| Qwen2.5-0.5B | 0.570 ± 0.029 | 0.327 ± 0.027 | 0.497 ± 0.029 | **0.495 ± 0.005** |

Values are mean ± stderr from `outputs/benchmarks/hw3_main/summary.csv`.

### SFT LoRA — held-out answer NLL (SmolLM2-135M, 250 steps, 2k train)

| Rank | Seed | Before | After | Δ | Train time |
|---|---:|---:|---:|---:|---:|
| 4 | 1337 | 1.9972 | **1.7495** | −0.2477 | 274 s |
| 4 | 42 | 1.9972 | **1.7495** | −0.2477 | 268 s |
| 16 | 1337 | 1.9972 | 1.7517 | −0.2455 | 274 s |
| 16 | 42 | 1.9972 | 1.7513 | −0.2459 | 280 s |
| 64 | 1337 | 1.9972 | 1.7522 | −0.2450 | 299 s |
| 64 | 42 | 1.9972 | 1.7519 | −0.2453 | 302 s |

All six adapters cut held-out answer loss by ≈ **0.25 nats**. Rank-4 is slightly best; larger ranks do not help under this budget.

![SFT rank vs answer loss](analysis/sft_rank_vs_answer_loss.png)

### Alignment tax — paired McNemar (base vs SFT adapters, 300 items)

Base SmolLM2-135M: ARC-Easy **0.553**, ARC-Challenge **0.277**, HellaSwag **0.437**.

| Task | Adapter Δ (pp) range | Significant (*p* &lt; 0.05) |
|---|---|---|
| ARC-Easy | −2.00 … +0.67 | **0 / 6** |
| ARC-Challenge | −0.67 … +0.67 | **0 / 6** |
| HellaSwag | +0.33 … +2.00 | **0 / 6** |

SFT improves instruction-style held-out loss but does **not** produce a statistically clear accuracy gain or tax on these matched knowledge items.

### DPO — validation reward metrics (Instruct + LoRA r=16, 100 steps)

| β | Reward acc (before → after) | Reward margin (before → after) |
|---|---|---|
| 0.05 | 0.500 → **0.608** | ≈0 → **0.036** |
| 0.10 | 0.500 → **0.608** | ≈0 → **0.069** |
| 0.50 | 0.500 → **0.614** | ≈0 → **0.259** |

Higher β yields a larger reward margin; accuracy gains plateau near **0.61**.

![DPO β vs reward accuracy](analysis/dpo_beta_vs_reward_accuracy.png)
![DPO β vs reward margin](analysis/dpo_beta_vs_reward_margin.png)

### Generation-quality proxies (50 held-out Alpaca prompts, greedy, 64-token cap)

| Model | EOS rate | Mean gen. tokens | Repeated 4-gram rate |
|---|---:|---:|---:|
| base SFT (SmolLM2-135M) | 0.00 | 64.0 | 0.435 |
| SFT rank-16 / seed 1337 | **0.64** | **41.4** | **0.094** |
| Instruct base | 0.24 | 53.8 | 0.091 |
| DPO β=0.05 | 0.16 | 56.8 | 0.041 |
| DPO β=0.10 | 0.16 | 56.8 | 0.042 |
| DPO β=0.50 | 0.18 | 56.5 | 0.042 |

SFT sharply raises EOS termination and cuts repetition vs the raw base. Relative to Instruct, DPO mainly lowers the repeated-4-gram rate (≈ **−0.05**); these are proxy metrics, not human preference scores.

![Benchmark chance / SE context](analysis/benchmark_with_chance_and_se.png)

---

## Repository layout

```text
LLM-from-scratch-HW3/
├── configs/                 # study.yaml + generated run configs
├── scripts/                 # pipeline, audits, iteration-03 follow-up
├── tests/                   # offline reproducibility checks
├── analysis/                # CSVs, plots, provenance, evidence checklist
├── notes/                   # model-card comparison template
├── outputs/                 # lightweight metrics / samples (no weights)
│   ├── bpb/  benchmarks/  sft/  dpo/
│   ├── architecture/  scoring_audit/
│   └── iteration_03_followup/
├── report/
│   ├── 019130137-LLM-FROM-SCRATCH-HW3 REPORT.docx
│   ├── 019130137-LLM-FROM-SCRATCH-HW3 REPORT.pdf
│   ├── HW3_Iteration_01_Report.docx
│   ├── HW3_Iteration_02_Report.docx
│   └── HW3_REPORT_OUTLINE.md
├── requirements-hw3.txt
└── RUN_ALL_README.txt
```

### Key paths

| Path | Contents |
|---|---|
| `configs/study.yaml` | Models, ranks, betas, sample sizes, time caps |
| `scripts/run_all_hw3.py` | End-to-end stage runner with checkpoints |
| `scripts/run_hw3.py` | Per-task launcher (BPB / SFT / DPO / bench) |
| `scripts/analyze_hw3.py` | Aggregate metrics → `analysis/` |
| `scripts/hw3_iteration_03_followup.py` | Paired McNemar + quality-50 sweep |
| `outputs/hw3_pipeline_progress.json` | Resume checklist for the full pipeline |

---

## What’s in Git vs kept local

| Commit to GitHub | Keep local |
|---|---|
| Configs, scripts, tests, notes, reports | LoRA / adapter weights (`*.safetensors`, `*.bin`, `*.pt`) |
| Metrics, YAML, CSV, JSON/JSONL, PNG | Evidence ZIPs (`HW3_Iteration_03_Evidence.zip`) |
| Provenance & analysis summaries | Runtime logs (`outputs/logs/`) |
| Lightweight benchmark samples | `.env`, caches, `.rocketride/` |

---

## Environment

```bash
cd ~/LLM-from-scratch-HW3
export NANOLM_DIR=~/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm
source "$NANOLM_DIR/.venv/bin/activate"
pip install -r requirements-hw3.txt   # into the nanolm venv if needed
```

Keep the Mac **plugged in with the lid open** for long runs. `caffeinate` blocks idle sleep, not clamshell sleep.

---

## Reproducing highlights

Offline tests (no downloads / no training):

```bash
python -m pytest tests/test_hw3_offline.py -q
```

Full pipeline (many hours; resumes finished stages):

```bash
/usr/bin/caffeinate -i python scripts/run_all_hw3.py --dry-run
/usr/bin/caffeinate -i python scripts/run_all_hw3.py
```

Stages: `doctor → generate → bpb → bench → crosscheck → architecture → sft → align → dpo → analyze → provenance`

Iteration 3 follow-up (uses existing adapters; no retraining):

```bash
/usr/bin/caffeinate -i python scripts/hw3_iteration_03_followup.py --dry-run
/usr/bin/caffeinate -i python scripts/hw3_iteration_03_followup.py
```

Outputs land in `outputs/iteration_03_followup/`. Optional packaging writes `HW3_Iteration_03_Evidence.zip` locally (gitignored).

More run notes: [`RUN_ALL_README.txt`](RUN_ALL_README.txt)

---

## Reports

| Document | Role |
|---|---|
| [`019130137-LLM-FROM-SCRATCH-HW3 REPORT.docx`](report/019130137-LLM-FROM-SCRATCH-HW3%20REPORT.docx) / [PDF](report/019130137-LLM-FROM-SCRATCH-HW3%20REPORT.pdf) | Final submission |
| [`report/HW3_Iteration_01_Report.docx`](report/HW3_Iteration_01_Report.docx) | Original experiment write-up |
| [`report/HW3_Iteration_02_Report.docx`](report/HW3_Iteration_02_Report.docx) | Revised analysis / corrections |
| [`report/HW3_REPORT_OUTLINE.md`](report/HW3_REPORT_OUTLINE.md) | Section outline |

---

## License / course use

Course homework artifact for SJSU Deep Learning. Upstream NanoLM tooling and model cards belong to their respective authors; this repo adds experiment configs, runners, metrics, and reports only.
