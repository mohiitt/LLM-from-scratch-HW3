"""Cheap unit tests: no GPU, model downloads, FineWeb files or instructor checkout."""
import importlib.util
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_hw3
import architecture_audit
import scoring_audit


def test_study_satisfies_required_design(monkeypatch):
    monkeypatch.setattr(run_hw3, "load_ref", lambda name: {"name":"reference","model":{},"data":{},"train":{}})
    s=run_hw3.settings()
    assert len(s['models'])>=3
    assert s['sft']['ranks']==[4,16,64]
    assert len(s['sft']['seeds'])==2
    assert s['dpo']['betas']==[.05,.1,.5]
    assert len(list(run_hw3.jobs('bpb',s)))==3
    assert len(list(run_hw3.jobs('sft',s)))==6
    assert len(list(run_hw3.jobs('dpo',s)))==3


def test_scoring_lengths_can_flip_winner():
    # A short answer can win on characters yet lose on token normalisation.
    scores=[-4.0,-7.0]
    raw,ch,tok=scoring_audit.predictions(scores,[4,10],[4,2])
    assert ch==1 and tok==0


def test_hybrid_kv_vs_full():
    fake={"text_config":{"model_type":"qwen3_5_text","hidden_size":2048,"num_hidden_layers":24,
          "num_attention_heads":8,"num_key_value_heads":2,"head_dim":256,
          "intermediate_size":6144,"vocab_size":248320,"tie_word_embeddings":True,
          "layer_types":(["linear_attention"]*3+["full_attention"])*6}}
    a=architecture_audit.analyze_text_config(fake,2)
    assert a['full_attention_layers']==6 and a['linear_attention_layers']==18
    assert a['kv_cache'][0]['full_vs_hybrid_full_kv_ratio']==4
    assert a['kv_cache'][0]['hybrid_full_kv_cache_bytes']==32768*6*2*2*256*2


def test_generated_config_only_changes_rank_and_seed(monkeypatch):
    def fake_load(name):
        return {'name':'base','model':{'name':'base','lora':True,'lora_r':16},
                'data':{'n_train':2000},'train':{'steps':250}}
    monkeypatch.setattr(run_hw3,'load_ref',fake_load)
    c=run_hw3.settings()
    x=list(run_hw3.jobs('sft',c))
    assert x[0][2]['model']['lora_r']==4
    assert x[-1][2]['model']['lora_r']==64
    assert {r[1] for r in x}=={1337,42}
    assert len({r[2]['train']['steps'] for r in x})==1
