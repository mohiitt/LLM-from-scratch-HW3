#!/usr/bin/env python3
"""Record reproducibility metadata without invoking model downloads."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
UP=Path(os.environ.get("NANOLM_DIR",str(Path.home()/"LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm"))).expanduser()


def git(directory, *args):
    try:
        return subprocess.check_output(["git",*args],cwd=directory,text=True,stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def package(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def main():
    info={"python":sys.version,"platform":platform.platform(),"processor":platform.processor(),
          "instructor_checkout":str(UP),"instructor_git_head":git(UP,"rev-parse","HEAD"),
          "instructor_git_dirty":bool(git(UP,"status","--porcelain")) if git(UP,"rev-parse","HEAD") else None,
          "hw3_git_head":git(ROOT,"rev-parse","HEAD"),
          "hw3_git_dirty":bool(git(ROOT,"status","--porcelain")) if git(ROOT,"rev-parse","HEAD") else None,
          "packages":{n:package(n) for n in ("torch","transformers","peft","lm-eval","datasets","huggingface-hub","numpy","PyYAML","matplotlib","scipy")}}
    out=ROOT/"analysis/provenance.json";out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(info,indent=2))
    print("Saved",out)
    print("Note: archived config+git revision may not be a clean source snapshot; disclose any dirty tree.")

if __name__=="__main__":main()
