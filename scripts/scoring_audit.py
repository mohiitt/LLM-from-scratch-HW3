#!/usr/bin/env python3
"""HW3 Task 2: the per-question character-vs-token normalization experiment.

Uses the instructor's ARC-Easy item loader/prompt and log-likelihood scoring,
but records all predictions rather than only aggregate accuracies. Runs without
modifying nanolm.benchmarks.mc_accuracy. Save outputs for an auditable flip count.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import time


def predictions(scores, char_lens, token_lens):
    def argmax(xs):
        return max(range(len(xs)), key=lambda i: xs[i])
    return (argmax(scores), argmax([s / max(1, n) for s, n in zip(scores, char_lens)]),
            argmax([s / max(1, n) for s, n in zip(scores, token_lens)]))


def evaluate(model_name, limit, out):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from nanolm.benchmarks import arc_items
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading {model_name} on {device}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device).eval()
    items = arc_items()[:limit]
    if not items:
        raise ValueError("No ARC-Easy items loaded")
    rows = []
    t0 = time.time()
    for j, item in enumerate(items):
        context = item["context"]
        ctx_tokens = tok(context, add_special_tokens=False)["input_ids"]
        scores = []
        char_lens = []
        token_lens = []
        for ch in item["choices"]:
            full = tok(context + ch, add_special_tokens=False)["input_ids"]
            n_ctx = len(ctx_tokens)
            if n_ctx < 1 or n_ctx >= len(full):
                raise ValueError(f"Unexpected token boundary in item {j}")
            ids = torch.tensor([full], device=device)
            with torch.no_grad():
                logp = model(ids).logits.float().log_softmax(-1)[0, n_ctx-1:-1]
                s = logp.gather(-1, ids[0, n_ctx:, None]).sum().item()
            scores.append(s)
            char_lens.append(len(ch.lstrip(" ")))
            # Token count of answer completion; exactly the tokens contributing to NLL.
            token_lens.append(len(full) - n_ctx)
        raw, char, tokens = predictions(scores, char_lens, token_lens)
        row = {"item": j, "label": int(item["label"]), "pred_raw": raw,
               "pred_char": char, "pred_token": tokens,
               "correct_raw": int(raw == item["label"]),
               "correct_char": int(char == item["label"]),
               "correct_token": int(tokens == item["label"]),
               "char_to_token_flip": int(char != tokens),
               "choice_nlls": json.dumps(scores), "choice_char_lengths": json.dumps(char_lens),
               "choice_token_lengths": json.dumps(token_lens)}
        rows.append(row)
        if (j+1) % 25 == 0:
            print(f"{j+1}/{len(items)} scored ({time.time()-t0:.0f}s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "arc_easy_per_question.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    summary = {"model": model_name, "limit": limit, "n": n, "n_flips_char_to_token": sum(r["char_to_token_flip"] for r in rows),
               "n_correct_char": sum(r["correct_char"] for r in rows),
               "n_correct_token": sum(r["correct_token"] for r in rows),
               "acc_raw": sum(r["correct_raw"] for r in rows)/n,
               "acc_char_norm": sum(r["correct_char"] for r in rows)/n,
               "acc_token_norm": sum(r["correct_token"] for r in rows)/n,
               "runtime_sec": round(time.time()-t0, 1),
               "methodology": "ARC-Easy test, instructor arc_items prompt, zero-shot; character normalization excludes leading choice delimiter, token normalization divides by number of scored continuation tokens."}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Note: For lm_eval agreement, verify identical prompts, choices, limit, and metric (acc vs acc_norm).")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--limit", type=int, default=300)
    p.add_argument("--out", type=Path, default=Path("outputs/scoring_audit"))
    a = p.parse_args()
    evaluate(a.model, a.limit, a.out)
