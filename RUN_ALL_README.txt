HW3 RUN-ALL ADD-ON
===================

Extract the ZIP into the EXISTING HW3 folder. It adds one new script and does
not overwrite any existing configurations, scripts, or experiment outputs.

  cd /Users/mohit/LLM-from-scratch-HW3
  unzip -o ~/Downloads/HW3_Run_All_AddOn.zip -d .

Run every task, preserving successful progress:

  /usr/bin/caffeinate -i python scripts/run_all_hw3.py

To preview the stage list without launching anything:

  python scripts/run_all_hw3.py --dry-run

On rerun, pipeline checkpoints skip successfully finished STAGES. Within
FineWeb BPB, SFT, and DPO, the existing HW3 runner also skips runs with
metrics.json. The instructor's benchmark runner resumes completed model/task
groups, not a partially processed question. If benchmark is currently incomplete,
it will be attempted again automatically.

Stages:
  doctor -> generate -> bpb -> bench -> crosscheck -> architecture ->
  sft -> align -> dpo -> analyze -> provenance

This full workflow can take many hours and download model weights/datasets.
Keep the Mac plugged in and its lid open. Caffeinate prevents idle sleep but
not normal clamshell sleep. If a stage fails, the pipeline stops rather than
silently ignoring errors. A partially interrupted SFT/DPO run can require
manual inspection/restart; this script NEVER deletes or overwrites partial
model outputs automatically.

Checkpoint file: outputs/hw3_pipeline_progress.json
  --dry-run       Preview pending stages only
  --from-stage X  Start at X (use carefully: earlier stages not verified)
  --reset-progress Clear the stage checklist only; preserves run results

If you change configs/study.yaml or scripts/run_hw3.py, old stage checkpoints
are invalidated automatically. Your already completed BPB runs remain on disk.
