#!/usr/bin/env python3
"""Reproducible HW3 orchestration of the instructor's nanolm interfaces.

Runs subprocesses from the instructor llm/ cwd so relative FineWeb paths resolve.
Never edits upstream files. Each training job has a stable output directory and
is skipped ONLY if metrics.json exists (an interrupted run is not resumed midstep).
"""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPSTREAM = (Path.home() / "LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm")


def settings():
    import yaml
    return yaml.safe_load((ROOT / "configs/study.yaml").read_text())


def upstream():
    return Path(os.environ.get("NANOLM_DIR", str(DEFAULT_UPSTREAM))).expanduser().resolve()


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s.replace("/", "_"))


def write_yaml(path, obj):
    import yaml
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(obj, sort_keys=False, allow_unicode=True))
    return path


def load_ref(name):
    import yaml
    p = upstream() / "nanolm/configs" / name
    if not p.is_file():
        raise FileNotFoundError(f"Instructor config absent: {p}; update NANOLM_DIR or pull instructor checkout")
    return yaml.safe_load(p.read_text())


def check_upstream():
    d = upstream()
    if not (d / "nanolm/finetune.py").is_file() or not (d / "nanolm/benchmarks.py").is_file():
        raise FileNotFoundError(f"Not a nanolm llm/ checkout: {d}\nSet NANOLM_DIR to the directory containing nanolm/")
    return d


def invoke(argv, *, log=None, dry=False, cwd=None):
    cwd = cwd or check_upstream()
    env = os.environ.copy()
    # Scripts under HW3 ROOT (e.g. scoring_audit.py) put their own directory on
    # sys.path[0], so cwd alone does not make `import nanolm` work. Prepend the
    # instructor checkout so both `python -m nanolm...` and local helpers resolve.
    up = str(check_upstream())
    env["PYTHONPATH"] = up + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    print("\n$", " ".join(map(str, argv)), flush=True)
    if dry:
        return
    if log:
        log = Path(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as f:
            with subprocess.Popen(list(map(str, argv)), cwd=cwd, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as proc:
                for line in proc.stdout:
                    f.write(line)
                    f.flush()
                    print(line, end="", flush=True)
                status = proc.wait()
        if status:
            raise RuntimeError(f"Exit {status}. Full log: {log}")
    else:
        subprocess.run(list(map(str, argv)), cwd=cwd, env=env, check=True)


def ft_config(kind, model, label, seed, overrides):
    basenames = {"bpb": "part2/P1_eval_bpb.yaml",
                 "sft": "part2/P2_sft_alpaca.yaml", "dpo": "part2/P3_dpo.yaml"}
    config = copy.deepcopy(load_ref(basenames[kind]))
    config["name"] = f"hw3_{kind}_{label}_s{seed}"
    config["seed"] = int(seed)
    config["run_dir"] = str((ROOT / "outputs" / kind / f"{label}_s{seed}").resolve())
    config["out_dir"] = str((ROOT / "outputs" / kind).resolve())
    config.setdefault("model", {})["name"] = model
    for dotted, value in overrides.items():
        a, b = dotted.split(".")
        config.setdefault(a, {})[b] = value
    return config


def jobs(kind, cfg):
    if kind == "bpb":
        for m in cfg["models"]:
            label = safe_name(m["name"])
            yield label, 1337, ft_config("bpb", m["hf"], label, 1337, {})
    elif kind == "sft":
        s = cfg["sft"]
        for rank in s["ranks"]:
            for seed in s["seeds"]:
                label = f"rank{rank}"
                changes = {"model.lora_r": int(rank), "data.n_train": int(s["n_train"]),
                           "data.n_val": int(s["n_val"]), "data.max_len": int(s["max_len"]),
                           "train.steps": int(s["steps"]), "train.batch_size": int(s["batch_size"]),
                           "train.grad_accum": int(s["grad_accum"]),
                           "train.max_time_sec": float(s["max_time_sec"])}
                yield label, seed, ft_config("sft", s["model"], label, seed, changes)
    elif kind == "dpo":
        s = cfg["dpo"]
        for beta in s["betas"]:
            label = "beta" + str(beta).replace(".", "p")
            changes = {"train.dpo_beta": float(beta), "data.n_train": int(s["n_train"]),
                       "data.n_val": int(s["n_val"]), "data.max_len": int(s["max_len"]),
                       "train.steps": int(s["steps"]), "train.batch_size": int(s["batch_size"]),
                       "train.grad_accum": int(s["grad_accum"]),
                       "train.max_time_sec": float(s["max_time_sec"])}
            yield label, s["seed"], ft_config("dpo", s["model"], label, s["seed"], changes)
    else:
        raise ValueError(kind)


def generated_jobs(kind, cfg):
    for label, seed, run_cfg in jobs(kind, cfg):
        p = write_yaml(ROOT / "configs/generated" / kind / f"{label}_s{seed}.yaml", run_cfg)
        yield label, seed, run_cfg, p


def do_ft(kind, cfg, args):
    all_jobs = list(generated_jobs(kind, cfg))
    if args.only:
        all_jobs = [j for j in all_jobs if args.only in j[0] or args.only == str(j[1])]
    for label, seed, c, conf in all_jobs:
        dest = Path(c["run_dir"])
        metrics = dest / "metrics.json"
        if metrics.is_file() and not args.force:
            # Never silently accept a completed run generated using different settings.
            resolved = dest / "config.yaml"
            if resolved.exists():
                import yaml
                existing = yaml.safe_load(resolved.read_text()) or {}
                check_keys = ["name", "seed"]
                check_nested = {"model": ["name", "lora_r"], "train": ["steps", "dpo_beta", "method"],
                                "data": ["n_train", "n_val", "max_len", "eval_docs"]}
                for key in check_keys:
                    if key in c and existing.get(key) != c[key]:
                        raise RuntimeError(f"Completed run config differs at {key}: {resolved}; do not silently reuse.")
                for group, keys in check_nested.items():
                    for key in keys:
                        wanted = c.get(group, {}).get(key)
                        if wanted is not None and existing.get(group, {}).get(key) != wanted:
                            raise RuntimeError(f"Completed run config differs at {group}.{key}: {resolved}")
            else:
                print(f"[WARNING] Cannot check config provenance: {resolved}")
            print(f"[SKIP] complete {kind}/{label}/seed={seed}")
            continue
        if dest.is_dir() and any(dest.iterdir()) and not args.force and not args.dry_run:
            raise RuntimeError(f"Partial output at {dest}. Inspect/backup first. Use --force to rerun and overwrite logs.")
        invoke([sys.executable, "-m", "nanolm.finetune", "-c", conf],
               log=ROOT / "outputs/logs" / f"{kind}_{label}_s{seed}.log" if not args.dry_run else None,
               dry=args.dry_run)
        if not args.dry_run and not metrics.is_file():
            raise RuntimeError(f"No metrics.json after run: {metrics}")


def bench_config(cfg, quick=False):
    c = copy.deepcopy(load_ref("part3/B2_laptop.yaml"))
    c["name"] = "hw3_quick_PILOT" if quick else "hw3_main"
    c["out_dir"] = str((ROOT / "outputs/benchmarks").resolve())
    c["models"] = copy.deepcopy(cfg["models"])
    if quick:
        for key, val in (("knowledge", "quick_knowledge_limit"), ("math", "quick_math_limit")):
            if key in c["task_groups"]:
                c["task_groups"][key]["limit"] = cfg["benchmark"][val]
    return c


def do_bench(cfg, args):
    c = bench_config(cfg, args.quick)
    y = write_yaml(ROOT / "configs/generated" / ("bench_pilot.yaml" if args.quick else "bench_main.yaml"), c)
    cmd = [sys.executable, "-m", "nanolm.benchmarks", "run", "-c", y,
           "--slots", str(cfg["benchmark"].get("slots", 1))]
    if args.dry_run:
        cmd.append("--dry-run")
    invoke(cmd)
    if not args.dry_run:
        invoke([sys.executable, "-m", "nanolm.benchmarks", "summary", Path(c["out_dir"]) / c["name"]])


def do_align(cfg, args):
    """SFT adapter score comparisons with exactly the task-1 benchmark settings.

    Runs only ARC Easy/Challenge by default to control cost; use --all-groups for
    full B2 matching. Separate output collection prevents overwriting task 1.
    """
    bench = bench_config(cfg)
    bench["name"] = "hw3_alignment_tax"
    base = cfg["sft"]["model"]
    models = [{"name": "base_sft_model", "hf": base, "dtype": "float32"}]
    for name, seed, c, _ in generated_jobs("sft", cfg):
        if args.only and args.only not in name and args.only != str(seed):
            continue
        adapter = Path(c["run_dir"]) / "adapter"
        if not adapter.is_dir():
            print(f"[NOT READY] {adapter}")
            continue
        models.append({"name": f"sft_{name}_s{seed}", "hf": base, "dtype": "float32", "peft": str(adapter)})
    bench["models"] = models
    if not args.all_groups:
        # Identical task definitions, shots and limits to Task 1; compare ARC first.
        original = bench["task_groups"]["knowledge"]
        original["tasks"] = ["arc_easy", "arc_challenge"]
        bench["task_groups"] = {"knowledge": original}
    y = write_yaml(ROOT / "configs/generated/bench_alignment.yaml", bench)
    print("[alignment] Only scores for exactly the same task, metric, few-shot setting and limit are comparable.")
    cmd = [sys.executable, "-m", "nanolm.benchmarks", "run", "-c", y, "--slots", "1"]
    if args.dry_run:
        cmd.append("--dry-run")
    invoke(cmd)
    if not args.dry_run:
        invoke([sys.executable, "-m", "nanolm.benchmarks", "summary", Path(bench["out_dir"]) / bench["name"]])


def do_crosscheck(cfg, args):
    model = cfg["crosscheck"]["model"]
    limit = cfg["crosscheck"].get("limit", 300)
    dev = "mps" if sys.platform == "darwin" else "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            dev = "cuda"
    except ImportError:
        pass
    # Matching ARC-Easy model, test split, zero-shot and limit; still verify prompt formatting.
    invoke([sys.executable, "-m", "nanolm.benchmarks", "crosscheck", model, "--limit", str(limit)],
           log=ROOT / "outputs/scoring_audit/instructor_crosscheck.log", dry=args.dry_run)
    invoke([sys.executable, "-m", "lm_eval", "--model", "hf", "--model_args", f"pretrained={model},dtype=float32",
            "--tasks", "arc_easy", "--num_fewshot", "0", "--limit", str(limit),
            "--batch_size", "1", "--device", dev,
            "--output_path", ROOT / "outputs/benchmarks/crosscheck_lm_eval"],
           log=ROOT / "outputs/scoring_audit/lm_eval_crosscheck.log", dry=args.dry_run)
    invoke([sys.executable, ROOT / "scripts/scoring_audit.py", "--model", model,
            "--limit", str(limit), "--out", ROOT / "outputs/scoring_audit"], dry=args.dry_run)


def do_architecture(cfg, args):
    a = cfg["architecture"]
    invoke([sys.executable, ROOT / "scripts/architecture_audit.py",
            "--hybrid", a["hybrid_model"], "--full", a["full_attention_model"],
            "--bytes", str(a["dtype_bytes"]), "--out", ROOT / "outputs/architecture"],
           dry=args.dry_run, cwd=ROOT)


def plan(cfg):
    for kind in ("bpb", "sft", "dpo"):
        j = list(jobs(kind, cfg))
        complete = sum((Path(r["run_dir"]) / "metrics.json").is_file() for _, _, r in j)
        print(f"{kind.upper():5s}: {complete}/{len(j)} complete")
        for label, seed, r in j:
            done = (Path(r["run_dir"]) / "metrics.json").is_file()
            print(f"  {'done' if done else 'todo':4s} {label:25s} seed={seed} ({r['model']['name']})")
    for name in ("hw3_main", "hw3_quick_PILOT", "hw3_alignment_tax"):
        root = ROOT / "outputs/benchmarks" / name
        print(f"BENCH {name}: {len(list(root.rglob('results_*.json'))) if root.exists() else 0} result files")


def doctor():
    print(f"HW3 project: {ROOT}")
    print(f"NANOLM_DIR: {upstream()}")
    print(f"Python: {sys.executable} ({sys.version.split()[0]})")
    for lib in ["yaml", "torch", "transformers", "peft", "lm_eval", "datasets", "huggingface_hub", "matplotlib"]:
        try:
            m = __import__(lib)
            print(f"  {lib}: available {getattr(m, '__version__', '')}")
        except Exception as e:
            print(f"  {lib}: MISSING / import failed ({type(e).__name__}: {e})")
    check_upstream()
    for ref in ("part2/P1_eval_bpb.yaml", "part2/P2_sft_alpaca.yaml",
                "part2/P3_dpo.yaml", "part3/B2_laptop.yaml"):
        load_ref(ref)
        print(f"  upstream config OK: {ref}")
    print("Check complete. Model weights/datasets are not downloaded by doctor.")


def main():
    ap = argparse.ArgumentParser(description="NanoLM HW3: planning, generation, and resumable experiment orchestration")
    ap.add_argument("phase", choices=["doctor", "plan", "generate", "bpb", "bench", "crosscheck", "sft", "dpo", "align", "architecture", "analyze", "provenance", "status"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quick", action="store_true", help="bench ONLY: reduced-sample pilot (never use as final results)")
    ap.add_argument("--only", default="", help="SFT/DPO/BPB filter: name substring or seed")
    ap.add_argument("--force", action="store_true", help="explicitly rerun and overwrite a partial run's logs")
    ap.add_argument("--all-groups", action="store_true", help="align: expensive, all Task 1 groups")
    args = ap.parse_args()
    cfg = settings()
    if args.phase == "doctor": doctor()
    elif args.phase in ("plan", "status"): plan(cfg)
    elif args.phase == "generate":
        check_upstream()
        for kind in ("bpb", "sft", "dpo"):
            for *_, path in generated_jobs(kind, cfg):
                print("Generated", path)
        write_yaml(ROOT / "configs/generated/bench_main.yaml", bench_config(cfg))
        write_yaml(ROOT / "configs/generated/bench_pilot.yaml", bench_config(cfg, quick=True))
        print("No models trained or downloaded.")
    elif args.phase in ("bpb", "sft", "dpo"): do_ft(args.phase, cfg, args)
    elif args.phase == "bench": do_bench(cfg, args)
    elif args.phase == "align": do_align(cfg, args)
    elif args.phase == "crosscheck": do_crosscheck(cfg, args)
    elif args.phase == "architecture": do_architecture(cfg, args)
    elif args.phase == "analyze":
        invoke([sys.executable, ROOT / "scripts/analyze_hw3.py", "--root", ROOT], cwd=ROOT)
    elif args.phase == "provenance":
        invoke([sys.executable, ROOT / "scripts/provenance.py"], cwd=ROOT)


if __name__ == "__main__":
    main()
