#!/usr/bin/env python3
"""HW3 reviewer evidence follow-up: matched item-level SFT evaluation + 50-prompt proxies.

Run from the HW3 project after unzipping this file into scripts/.
No training, no upstream source edits, and no model weights are included in ZIP exports.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path(os.environ.get('NANOLM_DIR', Path.home() / 'LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm')).expanduser().resolve()
OUT = ROOT / 'outputs' / 'iteration_03_followup'
BASE = 'HuggingFaceTB/SmolLM2-135M'
INSTRUCT = 'HuggingFaceTB/SmolLM2-135M-Instruct'
TASKS = ('arc_easy', 'arc_challenge', 'hellaswag')
SEEDS = (1337, 42)
RANKS = (4, 16, 64)
BETAS = ('0p05', '0p1', '0p5')


def write_csv(path: Path, rows: list[dict], cols: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print('[saved]', path)


def logged_cmd(argv, log: Path):
    env = dict(os.environ)
    env['PYTHONPATH'] = str(UPSTREAM) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env.setdefault('HF_DEACTIVATE_ASYNC_LOAD', '1')
    env.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    env.setdefault('TOKENIZERS_PARALLELISM', 'false')
    log.parent.mkdir(parents=True, exist_ok=True)
    print('[run]', ' '.join(map(str, argv)), flush=True)
    with log.open('w') as f:
        process = subprocess.Popen(list(map(str, argv)), cwd=UPSTREAM, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end='', flush=True)
            f.write(line)
            f.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f'Command failed with {code}; see {log}. Rerun the same follow-up command to resume.')


def adapters_exist():
    missing = []
    for rank in RANKS:
        for seed in SEEDS:
            folder = ROOT / f'outputs/sft/rank{rank}_s{seed}/adapter'
            if not (folder / 'adapter_config.json').exists():
                missing.append(str(folder))
    return missing


def models():
    out = [('base_sft_model', BASE, None)]
    for rank in RANKS:
        for seed in SEEDS:
            label = f'sft_rank{rank}_s{seed}'
            out.append((label, BASE, ROOT / f'outputs/sft/rank{rank}_s{seed}/adapter'))
    return out


def task_sample_path(folder: Path, task: str):
    possible = [p for p in folder.rglob('*.jsonl') if re.search(r'(^|_)samples_' + re.escape(task) + r'(_|\.|$)', p.name)]
    if not possible:
        possible = [p for p in folder.rglob('*.jsonl') if 'samples' in p.name and task in p.name]
    return max(possible, key=lambda p: p.stat().st_mtime) if possible else None


def collected(folder: Path):
    return bool(list(folder.rglob('results_*.json'))) and all(task_sample_path(folder, t) for t in TASKS)


def bench(args):
    root = OUT / 'paired_benchmarks'
    for label, model, adapter in models():
        folder = root / label
        if collected(folder):
            print('[skip] complete item-level benchmark', label)
            continue
        if adapter and not (adapter / 'adapter_config.json').exists() and not args.dry_run:
            raise FileNotFoundError(f'Adapter is not on disk (evidence ZIPs exclude weights): {adapter}')
        model_args = 'pretrained=' + model + ',dtype=float32'
        if adapter:
            model_args += ',peft=' + str(adapter)
        cmd = [sys.executable, '-m', 'lm_eval', '--model', 'hf', '--model_args', model_args,
               '--tasks', ','.join(TASKS), '--num_fewshot', '0', '--limit', '300',
               '--batch_size', '1', '--seed', '1234', '--device', args.device,
               '--log_samples', '--output_path', str(folder)]
        if args.dry_run:
            print('[dry-run]', ' '.join(cmd))
        else:
            logged_cmd(cmd, folder / 'command.log')
            if not collected(folder):
                raise RuntimeError(f'Expected results + per-task sample JSONL missing in {folder}')
    if not args.dry_run:
        analyze_bench()


def read_samples(folder, task):
    path = task_sample_path(folder, task)
    if not path:
        raise FileNotFoundError(f'No sample JSONL found for {task} in {folder}')
    result = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        metric = row.get('acc_norm', row.get('acc_norm,none'))
        if metric is None:
            raise ValueError(f'No acc_norm field in {path}; keys={sorted(row)}')
        key = str(row['doc_id'])
        if key in result:
            raise ValueError(f'Duplicate doc_id {key} in {path}')
        result[key] = (int(round(float(metric))), row.get('doc_hash'))
    return result


def exact_pvalue(b, c):
    # Exact two-sided McNemar / binomial test of discordant pairs.
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2 ** n))


def analyze_bench():
    root = OUT / 'paired_benchmarks'
    rows = []
    for task in TASKS:
        base = read_samples(root / 'base_sft_model', task)
        for label, _, _ in models()[1:]:
            variant = read_samples(root / label, task)
            if set(base) != set(variant):
                raise RuntimeError(f'Item IDs differ: {task}/{label}; recheck splits, limits and task versions')
            x, y = [], []
            for key in sorted(base, key=lambda k: int(k)):
                bx, hash1 = base[key]
                ay, hash2 = variant[key]
                if hash1 and hash2 and hash1 != hash2:
                    raise RuntimeError(f'Document hash mismatch {task}/{label}/doc_id={key}')
                x.append(bx)
                y.append(ay)
            n = len(x)
            b = sum(aa == 0 and bb == 1 for aa, bb in zip(x, y))
            c = sum(aa == 1 and bb == 0 for aa, bb in zip(x, y))
            diff = [aa - bb for bb, aa in zip(x, y)]
            mean = sum(diff) / n
            var = sum((v-mean)**2 for v in diff) / (n-1) if n > 1 else 0
            rows.append({'task':task,'adapter':label, 'n_paired':n,
                         'base_correct':sum(x),'adapter_correct':sum(y),
                         'base_acc':sum(x)/n,'adapter_acc':sum(y)/n,
                         'adapter_minus_base_pp':100*mean,
                         'paired_se_pp':100*math.sqrt(var/n),
                         'base_wrong_to_adapter_right':b,
                         'base_right_to_adapter_wrong':c,
                         'discordant':b+c, 'mcnemar_exact_two_sided_p':exact_pvalue(b,c)})
    cols=['task','adapter','n_paired','base_correct','adapter_correct','base_acc','adapter_acc',
          'adapter_minus_base_pp','paired_se_pp','base_wrong_to_adapter_right',
          'base_right_to_adapter_wrong','discordant','mcnemar_exact_two_sided_p']
    write_csv(OUT / 'paired_benchmarks/paired_mcnemar.csv', rows, cols)


def prompt_file():
    return OUT / 'quality_50/heldout_prompts.json'


def heldout_prompts():
    path = prompt_file()
    if path.is_file():
        items = json.loads(path.read_text())
        if len(items) != 50:
            raise ValueError('Held-out prompt cache exists but does not contain 50 records')
        return items
    # Professor's SFT split: random.Random(0), shuffled index block [:5*n_val] reserved for validation.
    from datasets import load_dataset
    ds = load_dataset('yahma/alpaca-cleaned', split='train')
    idx = list(range(len(ds)))
    random.Random(0).shuffle(idx)
    candidate_indices = idx[:500]
    chosen = []
    for index in candidate_indices:
        r=ds[index]
        p=r['instruction'] + (f"\n\n{r['input']}" if r.get('input') else '')
        if 12 <= len(p) <= 400:
            chosen.append({'dataset_index':int(index),'prompt':p})
        if len(chosen)>=50:
            break
    if len(chosen)<50:
        raise RuntimeError('Could not select 50 held-out prompts')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(chosen,indent=2,ensure_ascii=False))
    return chosen


def qmodels():
    return [('base_sft', BASE, None),
            ('sft_rank16_s1337', BASE, ROOT / 'outputs/sft/rank16_s1337/adapter'),
            ('base_instruct', INSTRUCT, None)] + [
                ('dpo_beta'+beta, INSTRUCT, ROOT / ('outputs/dpo/beta'+beta+'_s1337/adapter')) for beta in BETAS
            ]


def repetition_rate(tokens):
    grams = [tuple(tokens[i:i+4]) for i in range(max(0,len(tokens)-3))]
    return (len(grams) - len(set(grams))) / len(grams) if grams else 0.0


def quality(args):
    if args.dry_run:
        for label, model, adapter in qmodels():
            print('[dry-run] 50 prompts:', label, model, f'adapter={adapter}' if adapter else 'base model')
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    entries = heldout_prompts()
    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(1337)
    for label, model_name, adapter in qmodels():
        outpath=OUT / f'quality_50/{label}.jsonl'
        if outpath.is_file():
            try:
                got=[json.loads(line) for line in outpath.read_text().splitlines() if line.strip()]
                if len(got)==50 and [r.get('dataset_index') for r in got]==[r['dataset_index'] for r in entries]:
                    print('[skip] 50 held-out prompts',label)
                    continue
            except (ValueError,KeyError):
                pass
        if adapter and not (adapter / 'adapter_config.json').is_file():
            raise FileNotFoundError(f'Adapter missing: {adapter}')
        tok=AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        mdl=AutoModelForCausalLM.from_pretrained(model_name,dtype=torch.float32).to(device)
        if adapter:
            mdl=PeftModel.from_pretrained(mdl,str(adapter))
        mdl.eval()
        path=outpath
        path.parent.mkdir(parents=True,exist_ok=True)
        # Append after interruption only if every existing row matches prompt index order.
        existing=[]
        if path.exists():
            try:
                existing=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            except (ValueError,KeyError):
                existing=[]
        valid = len(existing) <= len(entries) and all(
            existing[i].get('dataset_index') == entries[i]['dataset_index'] for i in range(len(existing)))
        if not valid:
            backup=path.with_suffix('.jsonl.mismatched')
            path.rename(backup)
            existing=[]
        print('[quality]',label, 'resume at prompt',len(existing),flush=True)
        with path.open('a') as f:
            for item in entries[len(existing):]:
                p=item['prompt']
                if tok.chat_template:
                    ids=tok.apply_chat_template([{'role':'user','content':p}],add_generation_prompt=True,return_tensors='pt')
                    if hasattr(ids,'input_ids'): ids=ids['input_ids']
                else:
                    ids=tok.encode('### Instruction:\n'+p+'\n\n### Response:\n',return_tensors='pt')
                ids=ids.to(device)
                with torch.inference_mode():
                    outputs=mdl.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                            max_new_tokens=args.max_new_tokens,do_sample=False,
                            pad_token_id=tok.pad_token_id)
                new=outputs[0,ids.shape[1]:].detach().cpu().tolist()
                eos_value = tok.eos_token_id
                eos = set(eos_value) if isinstance(eos_value, (list, tuple)) else ({eos_value} if eos_value is not None else set())
                terminated=bool(eos.intersection(new))
                text=tok.decode(new,skip_special_tokens=True).strip()
                record={'dataset_index':item['dataset_index'],'prompt':p,'answer':text,
                        'generated_tokens':len(new),'eos_terminated':int(terminated),
                        'repeated_4gram_rate':repetition_rate(new),
                        'max_new_tokens':args.max_new_tokens,
                        'model':model_name,'adapter':str(adapter) if adapter else ''}
                f.write(json.dumps(record,ensure_ascii=False)+'\n')
                f.flush()
        del mdl
        if device=='mps': torch.mps.empty_cache()
        if device=='cuda': torch.cuda.empty_cache()
    analyze_quality()


def analyze_quality():
    rows=[]
    for label,_,_ in qmodels():
        path=OUT / f'quality_50/{label}.jsonl'
        if not path.exists():
            raise FileNotFoundError(path)
        data=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(data)!=50:
            raise RuntimeError(f'Incomplete quality results: {label}: {len(data)}/50')
        rows.append({'model':label,'n_prompts':len(data),
                     'eos_termination_fraction':sum(x['eos_terminated'] for x in data)/len(data),
                     'mean_generated_tokens':sum(x['generated_tokens'] for x in data)/len(data),
                     'mean_repeated_4gram_rate':sum(x['repeated_4gram_rate'] for x in data)/len(data),
                     'length_cap':data[0]['max_new_tokens']})
    write_csv(OUT / 'quality_50/quality_summary.csv',rows,list(rows[0]))
    comparisons=[]
    baselines={'sft_rank16_s1337':'base_sft',**{'dpo_beta'+b:'base_instruct' for b in BETAS}}
    d={r['model']:r for r in rows}
    for k,base in baselines.items():
        x=d[k]; y=d[base]
        comparisons.append({'model':k,'baseline':base,
                            'delta_eos_termination_pp':100*(x['eos_termination_fraction']-y['eos_termination_fraction']),
                            'delta_mean_generated_tokens':x['mean_generated_tokens']-y['mean_generated_tokens'],
                            'delta_repeated_4gram_rate':x['mean_repeated_4gram_rate']-y['mean_repeated_4gram_rate']})
    write_csv(OUT / 'quality_50/quality_deltas.csv',comparisons,list(comparisons[0]))


def dpo_recheck(args):
    """Optional: recompute exact 87-pair metrics with batch_size=1, no train, no upstream edits."""
    if args.dry_run:
        print('[dry-run] Re-evaluate each existing DPO adapter using evaluate_examples(batch_size=1)')
        return
    from dataclasses import replace
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel
    from nanolm.finetune import load_examples,evaluate_examples
    from nanolm.config import load_config,FTRunConfig
    from nanolm.device import get_device
    rows=[]
    for beta in BETAS:
        folder=ROOT / ('outputs/dpo/beta'+beta+'_s1337')
        adapter=folder/'adapter'
        if not (adapter/'adapter_config.json').exists():
            raise FileNotFoundError(adapter)
        cfg=load_config(str(folder/'config.yaml'),cls=FTRunConfig)
        cfg=replace(cfg,train=replace(cfg.train,batch_size=1))
        dinfo=get_device(cfg.device,cfg.precision)
        model=AutoModelForCausalLM.from_pretrained(cfg.model.name,dtype=torch.float32).to(dinfo.device)
        tok=AutoTokenizer.from_pretrained(cfg.model.name)
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        model=PeftModel.from_pretrained(model,str(adapter))
        _,validation=load_examples(cfg,tok)
        result=evaluate_examples(model,cfg,validation,tok,dinfo)
        row={'beta':cfg.train.dpo_beta,'n_validation_pairs':len(validation),
             'batch_size':1,**result}
        rows.append(row)
        print('[dpo]',row)
        del model
        if str(dinfo.device)=='mps':torch.mps.empty_cache()
    write_csv(OUT/'dpo_recheck/batch1_equal_pair_metrics.csv',rows,list(rows[0]))


def package():
    zpath=ROOT/'HW3_Iteration_03_Evidence.zip'
    src=OUT
    if not src.exists():
        print('No outputs yet; run benchmarks/quality first.')
        return
    n=0
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for p in src.rglob('*'):
            if not p.is_file():continue
            if p.suffix.lower() not in ('.csv','.json','.jsonl','.md','.txt','.log','.yaml'):
                continue
            # Token logs and prompt strings intentionally included as auditable evidence.
            z.write(p,p.relative_to(ROOT));n+=1
        script=ROOT/'scripts/hw3_iteration_03_followup.py'
        z.write(script,script.relative_to(ROOT));n+=1
    print('[zip]',zpath,'files=',n,'bytes=',zpath.stat().st_size)


def main():
    ap=argparse.ArgumentParser(description='Single-command HW3 reviewer follow-up. No training performed.')
    ap.add_argument('--phase',choices=('all','bench','quality','dpo','analyze','pack'),default='all')
    ap.add_argument('--device',choices=('mps','cpu','cuda'),default='mps' if sys.platform=='darwin' else 'cpu')
    ap.add_argument('--max-new-tokens',type=int,default=64)
    ap.add_argument('--include-dpo-correction',action='store_true',help='Optional batch_size=1 re-eval of all three DPO adapters')
    ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args()
    if args.max_new_tokens<1:ap.error('--max-new-tokens must be positive')
    if args.phase in ('bench','all'):
        bench(args)
    if args.phase in ('quality','all'):
        quality(args)
    if args.phase=='dpo' or (args.phase=='all' and args.include_dpo_correction):
        dpo_recheck(args)
    if args.phase=='analyze':
        analyze_bench();analyze_quality()
    if not args.dry_run and args.phase in ('pack','all','bench','quality','dpo','analyze'):
        package()

if __name__=='__main__':
    main()
