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

## Highlights

| Study | Setup | Takeaway |
|---|---|---|
| **FineWeb BPB** | 3 models · seed 1337 · 200 eval docs | SmolLM2-360M ≈ **0.928** · Qwen2.5-0.5B ≈ **0.951** · SmolLM2-135M ≈ **1.010** |
| **SFT (LoRA)** | ranks 4 / 16 / 64 · seeds 1337 & 42 · 250 steps | Held-out answer loss drops (e.g. rank-16/1337: **1.997 → 1.752**) |
| **Alignment tax** | Same ARC/HellaSwag items · base vs adapters | Paired deltas stay within noise; McNemar *p* mostly ≫ 0.05 |
| **DPO** | β ∈ {0.05, 0.1, 0.5} · Instruct + LoRA | Reward accuracy / margin improve; generation proxies change modestly |
| **Quality proxy (50 prompts)** | Greedy · 64-token cap | SFT raises EOS rate (**0 → 0.64**) and cuts 4-gram repetition vs base |

Plots and tables: [`analysis/`](analysis/) · paired results: [`outputs/iteration_03_followup/`](outputs/iteration_03_followup/)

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
