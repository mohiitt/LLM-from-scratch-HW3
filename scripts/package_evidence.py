#!/usr/bin/env python3
"""Package only portable HW3 evidence for a reviewer, never model weights."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import argparse

ROOT=Path(__file__).resolve().parents[1]
VALID={".csv",".png",".md",".json",".yaml",".jsonl",".txt",".py"}
BANNED={"adapter", "checkpoints", "cache", "hf_cache", ".venv", "__pycache__"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out", type=Path,default=ROOT.parent/"HW3_Evidence_Review.zip")
    p.add_argument("--include-logs",action="store_true",help="Include full stdout logs (may contain local paths)")
    a=p.parse_args()
    paths=[]
    for sub in ("README.md","configs","scripts","analysis","notes","report","outputs"):
        base=ROOT/sub
        if not base.exists():continue
        iterator=[base] if base.is_file() else base.rglob("*")
        for f in iterator:
            if not f.is_file() or f.suffix.lower() not in VALID:continue
            if any(x in BANNED for x in f.relative_to(ROOT).parts):continue
            if not a.include_logs and f.name=="stdout.log":continue
            if f.stat().st_size>20_000_000:continue
            paths.append(f)
    with ZipFile(a.out,"w",ZIP_DEFLATED) as z:
        for f in sorted(set(paths)):
            z.write(f, f.relative_to(ROOT))
    print(f"Packed {len(paths)} files into {a.out}")
    print("WARNING: review local paths/usernames in logs before publishing the ZIP.")

if __name__=="__main__":main()
