#!/usr/bin/env python3
"""Single-command HW3 pipeline using the existing scripts/run_hw3.py.

From the HW3 project directory:
    python scripts/run_all_hw3.py

Safe to run again after interruption: completed stages have a checkpoint;
within BPB/SFT/DPO, the existing runner skips runs with metrics.json;
within the benchmark, NanoLM resumes at its saved model/task-group level.
No incomplete training directory is silently removed or overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_hw3.py"
STAGES = (
    ("doctor", "Check environment and instructor configuration"),
    ("generate", "Generate experiment configurations"),
    ("bpb", "Task 1: evaluate pretrained models on FineWeb"),
    ("bench", "Task 1: benchmark models (resume completed groups)"),
    ("crosscheck", "Task 2: scoring-rule cross-check"),
    ("architecture", "Task 5: architecture and KV-cache calculations"),
    ("sft", "Task 3: six LoRA fine-tuning experiments"),
    ("align", "Task 3: benchmark completed SFT adapters"),
    ("dpo", "Task 4: three DPO beta experiments"),
    ("analyze", "Consolidate results and produce figures"),
    ("provenance", "Record local software/source provenance"),
)
PROGRESS = ROOT / "outputs" / "hw3_pipeline_progress.json"


def digest() -> str:
    """Invalidate stage checkpoints when experiment settings or runner change."""
    h = hashlib.sha256()
    for file in (ROOT / "configs" / "study.yaml", RUNNER):
        if not file.is_file():
            raise FileNotFoundError(f"Missing required HW3 file: {file}")
        h.update(file.name.encode())
        h.update(file.read_bytes())
    return h.hexdigest()


def load_progress(fingerprint: str) -> dict:
    if not PROGRESS.is_file():
        return {"fingerprint": fingerprint, "completed": {}}
    existing = json.loads(PROGRESS.read_text())
    if existing.get("fingerprint") != fingerprint:
        print("[INFO] Experiment settings/runner changed; previous stage checkpoints are not reused.", flush=True)
        return {"fingerprint": fingerprint, "completed": {}}
    if not isinstance(existing.get("completed"), dict):
        raise ValueError(f"Bad checkpoint format: {PROGRESS}")
    return existing


def save_progress(data: dict) -> None:
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    temporary = PROGRESS.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, PROGRESS)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all HW3 NanoLM stages; resume safely after interruption.")
    parser.add_argument("--dry-run", action="store_true", help="Show planned stages; do not run or download anything")
    parser.add_argument("--from-stage", choices=[s for s, _ in STAGES],
                        help="Start at this stage, skipping earlier stages without changing their saved state")
    parser.add_argument("--reset-progress", action="store_true",
                        help="Clear only the pipeline stage checklist, never training outputs")
    args = parser.parse_args()

    if not RUNNER.is_file():
        print(f"[ERROR] Missing {RUNNER}. Extract this file into the existing HW3 project.", file=sys.stderr)
        return 2
    if not (ROOT / "configs" / "study.yaml").is_file():
        print(f"[ERROR] Missing {ROOT / 'configs/study.yaml'}", file=sys.stderr)
        return 2

    fingerprint = digest()
    state = load_progress(fingerprint)
    if args.reset_progress:
        state = {"fingerprint": fingerprint, "completed": {}}
        if not args.dry_run:
            save_progress(state)

    selected = False if args.from_stage else True
    print("\nHW3 single-command pipeline", flush=True)
    print(f"Project: {ROOT}", flush=True)
    print(f"Python: {sys.executable}", flush=True)
    print(f"Progress: {PROGRESS}", flush=True)
    print("Completed fine-tuning runs are skipped by run_hw3.py; partial runs are never overwritten.\n", flush=True)

    for i, (phase, description) in enumerate(STAGES, 1):
        if phase == args.from_stage:
            selected = True
        if not selected:
            print(f"[OUT OF SCOPE] {phase}: {description}", flush=True)
            continue
        if phase in state["completed"]:
            print(f"[{i:02}/{len(STAGES):02}] [SKIP COMPLETED] {phase}", flush=True)
            continue
        print(f"[{i:02}/{len(STAGES):02}] {description} ({phase})", flush=True)
        if args.dry_run:
            continue
        command = [sys.executable, str(RUNNER), phase]
        print("$", " ".join(command), flush=True)
        try:
            subprocess.run(command, cwd=ROOT, check=True)
        except KeyboardInterrupt:
            print(f"\n[INTERRUPTED] {phase}. Rerun this same command to continue.", file=sys.stderr)
            return 130
        except subprocess.CalledProcessError as exc:
            print(f"\n[STOPPED] {phase} returned exit code {exc.returncode}.", file=sys.stderr)
            print("Earlier stages remain recorded. Rerun after fixing the error.", file=sys.stderr)
            print("If an SFT/DPO job was interrupted, the existing runner requires inspecting its partial output;", file=sys.stderr)
            print("it will not overwrite partial training automatically.", file=sys.stderr)
            return exc.returncode or 1

        state["completed"][phase] = datetime.now(timezone.utc).isoformat()
        save_progress(state)
        print(f"[DONE] {phase}\n", flush=True)

    if args.dry_run:
        print("\nDry run only: no experiments, downloads, or checkpoints written.", flush=True)
    else:
        print("\nAll HW3 pipeline stages completed. Run `python scripts/run_hw3.py status` to inspect results.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
