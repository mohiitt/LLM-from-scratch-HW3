#!/usr/bin/env python3
"""Make evidence-only HW3 tables and figures. No fabricated/missing results."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import statistics as stats


def write_csv(path, rows):
    if not rows:
        print("Not generated (no data):", path.name)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("Saved", path)


def asnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def sample_sd(xs):
    return stats.stdev(xs) if len(xs)>1 else None


def summarize_runs(root, out):
    rows = []
    for kind in ("bpb", "sft", "dpo"):
        for mpath in sorted((root / "outputs" / kind).glob("*/metrics.json")):
            j = json.loads(mpath.read_text())
            cfg_path = mpath.parent / "config.yaml"
            cf = {}
            if cfg_path.is_file():
                import yaml
                cf = yaml.safe_load(cfg_path.read_text())
            row = {"kind":kind,"run": mpath.parent.name,"model":j.get("model"),"seed":j.get("seed"),
                   "params":j.get("params"),"trainable_params":j.get("trainable_params"),
                   "steps":j.get("steps"),"configured_steps":cf.get("train",{}).get("steps"),
                   "hit_step_target": (j.get("steps") == cf.get("train",{}).get("steps") if "steps" in cf.get("train",{}) else None),
                   "train_time_sec":j.get("train_time_sec"),
                   "val_bpb":j.get("val_bpb"),"eval_docs":j.get("eval_docs"),
                   "before_answer_loss":j.get("before_val_response_nll"),
                   "after_answer_loss":j.get("after_val_response_nll"),
                   "before_reward_accuracy":j.get("before_val_reward_acc"),
                   "after_reward_accuracy":j.get("after_val_reward_acc"),
                   "before_reward_margin":j.get("before_val_reward_margin"),
                   "after_reward_margin":j.get("after_val_reward_margin"),
                   "lora_rank":cf.get("model",{}).get("lora_r"),
                   "dpo_beta":cf.get("train",{}).get("dpo_beta"),
                   "n_train":j.get("n_train_examples")}
            rows.append(row)
    write_csv(out / "finetune_runs.csv", rows)
    return rows


def get_count(data, task):
    # EleutherAI harness versions provide either integer or mapping counts.
    n = data.get("n-samples", {}).get(task)
    if isinstance(n, dict):
        return n.get("effective") or n.get("original")
    if isinstance(n, (int, float)):
        return n
    return None


def bench_rows(root, out):
    rows=[]
    metric_priority=("acc_norm,none","acc,none","exact_match,flexible-extract",
                     "exact_match,strict-match","prompt_level_strict_acc,none","inst_level_strict_acc,none")
    chance_map={"hellaswag":0.25,"mmlu":0.25,"arc_easy":0.25,"arc_challenge":0.25}
    for path in sorted((root / "outputs/benchmarks").rglob("results_*.json")):
        data=json.loads(path.read_text())
        parts=path.relative_to(root / "outputs/benchmarks").parts
        if len(parts)<3: continue
        study, model=parts[0], parts[1]
        for task, metrics in data.get("results",{}).items():
            # Avoid per-subject MMLU rows in aggregate chart, but retain in CSV.
            candidates=[k for k in metric_priority if asnum(metrics.get(k))]
            if not candidates: continue
            key=candidates[0]
            val=float(metrics[key])
            n=get_count(data, task)
            # Harness may report SE; prefer its actual method over an inferred n.
            metric_stderr_key=key.replace(",", "_stderr,")
            se=metrics.get(metric_stderr_key)
            if not asnum(se):
                se=math.sqrt(val*(1-val)/n) if asnum(n) and n>0 and 0<=val<=1 else None
            chance=chance_map.get(task)
            rows.append({"study":study,"model":model,"task":task,"metric":key,
                         "value":val,"n":n,"stderr":se,"chance_approx":chance,
                         "chance_note":"ARC choice counts may vary; 0.25 is an indicative 4-choice chance, not exact" if task.startswith("arc") else "nominal four-choice chance" if chance is not None else "not applicable / not defined"})
    write_csv(out / "benchmark_results.csv", rows)
    return rows


def make_figures(rows, benches, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: skipping plots")
        return
    sft=[r for r in rows if r["kind"]=="sft" and asnum(r.get("after_answer_loss"))]
    if sft:
        fig, ax=plt.subplots(figsize=(8.4,4.7))
        by_rank={}
        for r in sft:
            rank=r["lora_rank"]
            by_rank.setdefault(rank,[]).append(r)
            ax.scatter(rank,r["after_answer_loss"],alpha=.5,marker="o")
        xs=sorted(by_rank)
        ax.plot(xs,[stats.mean(t["after_answer_loss"] for t in by_rank[x]) for x in xs],marker="D",label="After SFT (mean)")
        ax.plot(xs,[stats.mean(t["before_answer_loss"] for t in by_rank[x] if asnum(t["before_answer_loss"])) for x in xs],linestyle="--",marker="s",label="Before SFT (mean)")
        ax.set_xscale("log",base=2); ax.set_xticks(xs,[str(v) for v in xs]); ax.set_xlabel("LoRA rank (log scale)")
        ax.set_ylabel("Held-out answer loss (nats/token; lower is better)")
        ax.set_title("HW3 supervised fine-tuning: individual seeds and group means")
        ax.legend(); fig.tight_layout(); fig.savefig(out/"sft_rank_vs_answer_loss.png",dpi=170); plt.close(fig)
    dpo=[r for r in rows if r["kind"]=="dpo" and asnum(r.get("after_reward_accuracy"))]
    if dpo:
        for field, ylabel, filename in (("after_reward_accuracy","Held-out reward accuracy","dpo_beta_vs_reward_accuracy.png"),
                                        ("after_reward_margin","Held-out reward margin","dpo_beta_vs_reward_margin.png")):
            d=[r for r in dpo if asnum(r.get(field))]
            if not d: continue
            d.sort(key=lambda r:r["dpo_beta"])
            fig,ax=plt.subplots(figsize=(7.4,4.6))
            ax.plot([r["dpo_beta"] for r in d],[r[field] for r in d],marker="o")
            ax.set_xscale("log"); ax.set_xlabel("DPO beta (log scale)"); ax.set_ylabel(ylabel)
            ax.set_title("HW3 preference tuning: measured outcomes")
            fig.tight_layout(); fig.savefig(out/filename,dpi=170); plt.close(fig)
    b=[r for r in benches if r["study"]=="hw3_main" and r["task"] in ("arc_easy","arc_challenge","hellaswag","mmlu")]
    if b:
        tasks=sorted({r["task"] for r in b})
        models=sorted({r["model"] for r in b})
        fig, ax=plt.subplots(figsize=(9,5))
        for i,model in enumerate(models):
            xs=[];ys=[];err=[]
            for j,task in enumerate(tasks):
                v=next((r for r in b if r["model"]==model and r["task"]==task),None)
                if v:
                    xs.append(j+(i-(len(models)-1)/2)*0.16); ys.append(v["value"])
                    err.append(v["stderr"] if asnum(v["stderr"]) else 0)
            if xs: ax.errorbar(xs,ys,yerr=err,fmt="o",capsize=2,label=model)
        for j,task in enumerate(tasks):
            if task in ("hellaswag","mmlu","arc_easy","arc_challenge"):
                ax.plot([j-.35,j+.35],[.25,.25],linestyle=":",color="gray",linewidth=1.5)
        ax.set_xticks(range(len(tasks)),tasks);ax.set_ylabel("Accuracy (higher is better)");ax.set_ylim(0,1)
        ax.set_title("HW3 benchmarks | error bars: reported SE or binomial SE if n known")
        ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/"benchmark_with_chance_and_se.png",dpi=170);plt.close(fig)


def write_report_notes(rows, benches, out):
    notes=["# HW3 evidence inventory (auto-generated; not a completed report)","",
           "Nothing below substitutes for checked model-card comparisons or qualitative sample assessment.","",
           "## Experiment counts", ""]
    for kind in ("bpb","sft","dpo"):
        k=[r for r in rows if r["kind"]==kind]
        notes.append(f"- {kind}: {len(k)} completed metrics files")
    notes.extend([f"- benchmark results: {len(benches)} task/metric rows", "",
                  "## Required report claims to check manually", "",
                  "1. Compare 3 model cards only for the *same* benchmark, shots, scoring and thinking/template choices.",
                  "2. Explain near/below chance using actual sample sizes, choice counts and SE; do not rank models on noise.",
                  "3. Inspect `outputs/scoring_audit/summary.json` and per-question flip CSV; verify prompt comparability to lm_eval.",
                  "4. For SFT: report held-out before/after losses, matched-prompt samples, and the ARC alignment tax with adapters.",
                  "5. For DPO: report reward accuracy, margin, and same-prompt qualitative before/after differences.",
                  "6. For architecture: report config-derived component counts and 32k/262k KV memory, including excluded linear state.",
                  "7. Explain what SFT/DPO did *not* change; avoid unsupported causal claims.",""])
    (out/"evidence_checklist.md").write_text("\n".join(notes))


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);a=p.parse_args()
    out=a.root/"analysis";out.mkdir(exist_ok=True)
    rows=summarize_runs(a.root,out)
    benches=bench_rows(a.root,out)
    make_figures(rows,benches,out)
    write_report_notes(rows,benches,out)
    print("Wrote evidence checklist. Missing data are omitted, never filled with invented results.")

if __name__=="__main__":main()
