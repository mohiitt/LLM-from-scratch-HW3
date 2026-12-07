#!/usr/bin/env python3
"""HW3 Task 5: config-driven architecture and KV-cache audit.

Read only config.json, without downloading model weights. Dense full-attention
projection, gated-MLP and embedding counts are arithmetic estimates; linear
attention module internals vary by implementation and cannot be recovered
exactly from these config keys. Clearly distinguish lower-bound counts from
an actual model.state_dict enumeration.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def get_config(model_or_path):
    p = Path(model_or_path)
    if p.exists():
        return json.loads(p.read_text())
    from huggingface_hub import hf_hub_download
    return json.loads(Path(hf_hub_download(repo_id=model_or_path, filename="config.json")).read_text())


def analyze_text_config(raw, bytes_per_element=2):
    t = raw.get("text_config", raw)
    dim = int(t["hidden_size"])
    layers = int(t["num_hidden_layers"])
    heads = int(t["num_attention_heads"])
    kvheads = int(t.get("num_key_value_heads", heads))
    hdim = int(t.get("head_dim", dim // heads))
    inter = int(t.get("intermediate_size", 4*dim))
    vocab = int(t["vocab_size"])
    layer_types = t.get("layer_types")
    if layer_types:
        if len(layer_types) != layers:
            raise ValueError("layer_types length and num_hidden_layers mismatch")
        is_full = ["full_attention" in str(x) for x in layer_types]
    elif t.get("full_attention_interval"):
        f = int(t["full_attention_interval"])
        is_full = [i % f == (f-1) for i in range(layers)]
    else:
        is_full = [True]*layers
    nfull = sum(is_full)
    nlinear = layers - nfull
    # Qwen and common GQA decoder arithmetic. Full attention projection weights:
    # Q:[H*hdim,D], K/V:[Hkv*hdim,D], O:[D,H*hdim]
    full_q = dim * heads * hdim
    full_kv = 2 * dim * kvheads * hdim
    full_o = dim * heads * hdim
    full_proj_per_layer = full_q + full_kv + full_o
    gated_mlp = 3 * dim * inter  # SwiGLU gate, up, down (weights, no bias)
    rms_norm = 2 * dim          # two main layer RMSNorm scales (approx)
    embed = vocab * dim
    lm_head = 0 if t.get("tie_word_embeddings", raw.get("tie_word_embeddings", False)) else embed
    # linear gated-delta networks contain projections / convolution / gating;
    # no claim made about exact linear-attention parameters without weights.
    kv_per_token_per_full_layer = 2 * kvheads * hdim * bytes_per_element
    lengths = [32768, 262144]
    cache = []
    for seq in lengths:
        hybrid = seq * kv_per_token_per_full_layer * nfull
        allfull = seq * kv_per_token_per_full_layer * layers
        cache.append({"sequence": seq, "hybrid_full_kv_cache_bytes": hybrid,
                      "full_attention_counterfactual_kv_cache_bytes": allfull,
                      "hybrid_full_kv_cache_gib": hybrid / (1024**3),
                      "full_attention_counterfactual_kv_cache_gib": allfull / (1024**3),
                      "full_vs_hybrid_full_kv_ratio": allfull/hybrid if hybrid else None})
    # For hybrid, linear-attention recurrent state is an ADDITIONAL memory cost.
    known_params = embed + lm_head + layers * gated_mlp + nfull * full_proj_per_layer + layers*rms_norm + dim
    return {"model_type": t.get("model_type", raw.get("model_type")), "hidden_size": dim,
            "num_hidden_layers": layers, "full_attention_layers": nfull, "linear_attention_layers": nlinear,
            "num_heads": heads, "num_kv_heads": kvheads, "head_dim": hdim,
            "intermediate_size": inter, "vocab_size": vocab,
            "dense_parameter_estimates": {"token_embedding": embed, "lm_head_untied": lm_head,
                "gated_mlp_per_layer": gated_mlp, "gated_mlp_all_layers": gated_mlp * layers,
                "full_attention_projections_per_layer": full_proj_per_layer,
                "full_attention_projections_all_full_layers": full_proj_per_layer * nfull,
                "rmsnorm_scales_approx": layers * rms_norm + dim,
                "known_components_lower_bound_not_exact_total": known_params},
            "kv_cache": cache,
            "caveats": ["KV values count only conventional full-attention K and V, batch=1, no beam search, no cache quantization.",
                        "Linear-attention recurrent state and convolution state are excluded from hybrid KV estimates.",
                        "Known-components parameter tally excludes implementation-specific linear-attention blocks, gates, conv, biases, MTP and multimodal vision; do not present as exact total.",
                        "Config-derived values are theoretical, not peak allocated GPU memory."]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hybrid", default="Qwen/Qwen3.5-2B")
    p.add_argument("--full", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--bytes", type=int, default=2, choices=[2,4])
    p.add_argument("--out", type=Path, default=Path("outputs/architecture"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = {"hybrid_model": a.hybrid, "full_attention_model": a.full,
            "hybrid": analyze_text_config(get_config(a.hybrid), a.bytes),
            "full_attention": analyze_text_config(get_config(a.full), a.bytes)}
    (a.out / "architecture_audit.json").write_text(json.dumps(data, indent=2))
    lines = ["# Architecture and KV cache audit", "", "All estimates assume batch=1 and " + str(a.bytes) + " bytes per element.", ""]
    for key, nm in (("hybrid", a.hybrid), ("full_attention", a.full)):
        m = data[key]
        lines.extend([f"## {nm}", "", f"Text layers: {m['num_hidden_layers']}; full attention: {m['full_attention_layers']}; linear attention: {m['linear_attention_layers']}.", "",
                      "Known components (parameter estimates, not total):", ""])
        for k, v in m["dense_parameter_estimates"].items():
            lines.append(f"- {k}: {v:,}")
        lines.extend(["", "Full-attention KV-cache contribution:", ""])
        for row in m["kv_cache"]:
            lines.append(f"- {row['sequence']:,} tokens: {row['hybrid_full_kv_cache_gib']:.3f} GiB; all-full counterfactual for same dimensions {row['full_attention_counterfactual_kv_cache_gib']:.3f} GiB")
        lines.extend(["", "Caveats:"] + ["- " + x for x in m["caveats"]] + [""])
    (a.out / "architecture_audit.md").write_text("\n".join(lines))
    print("Saved", a.out / "architecture_audit.json")
    print("Saved", a.out / "architecture_audit.md")
    for k in ("hybrid", "full_attention"):
        m = data[k]
        print(f"{k}: full layers {m['full_attention_layers']}/{m['num_hidden_layers']}; 32k full-KV {m['kv_cache'][0]['hybrid_full_kv_cache_gib']:.3f} GiB")


if __name__ == "__main__": main()
