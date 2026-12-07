#!/usr/bin/env python3
"""Optional reversible, precisely scoped instructor mc_accuracy change.

Default --inspect only. Apply changes ONE line of the professor's benchmarks.py;
backs up original in HW3 outputs so the exact source can be restored. Alternative
without changing upstream: run scoring_audit.py to get itemwise flips.
"""
import argparse
import hashlib
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
UP=Path(os.environ.get("NANOLM_DIR",str(Path.home()/"LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm")))
TARGET=UP/"nanolm/benchmarks.py"
OLD='norms.append(s / len(ch.lstrip(" ")))' 
NEW='norms.append(s / max(1, len(full) - n_ctx))  # HW3 token normalization experiment'
BACK=ROOT/"outputs/patches/benchmarks.py.original"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["inspect","apply","restore"],default="inspect",nargs="?")
    a=p.parse_args()
    if not TARGET.is_file():raise SystemExit(f"No professor benchmarks.py at {TARGET}; set NANOLM_DIR")
    source=TARGET.read_text()
    if a.action=="inspect":
        print("Target:",TARGET)
        print("Unmodified:", OLD in source)
        print("Token-patched:", NEW in source)
        print("Original backup exists:",BACK.exists())
    elif a.action=="apply":
        if source.count(OLD)!=1 or NEW in source:
            raise SystemExit("Refusing: expected a single exact original line. Review upstream before editing.")
        if BACK.exists():raise SystemExit("Backup already exists; restore or archive it before applying again.")
        BACK.parent.mkdir(parents=True,exist_ok=True)
        BACK.write_text(source)
        TARGET.write_text(source.replace(OLD,NEW,1))
        print("Patched ONE line. Original backed up at",BACK)
        print("Use restore before running the original character-normalized crosscheck again.")
    else:
        if not BACK.exists():raise SystemExit("No original backup exists, refusing to restore")
        if NEW not in source:raise SystemExit("Current source is not in the expected patched state; refusing to overwrite")
        original=BACK.read_text()
        if source.replace(NEW,OLD,1)!=original:
            raise SystemExit("Additional modifications detected, refusing to overwrite")
        TARGET.write_text(original);BACK.unlink()
        print("Exact original restored")


if __name__=="__main__":main()
