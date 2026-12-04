"""A tiny Ergo with every parameter random, written in both published checkpoint layouts. Needs transformers with
Ergo (>= 5.26.0).

- `bf16/`: what Hugging Face's `ErgoForCausalLM.save_pretrained` writes, that is its own reading of the published layout
  (the renames and [in, out] transposes of transformers' `conversion_mapping.py`), with the routed experts as BF16
  [E, in, out]: the layout of Amazon-FMR/Ergo-bf16.
- `mxfp4/`: the same weights with the routed experts as MXFP4 [E, out, in/2] codes and E8M0 scales [E, out, in/32] in
  two shards with an index: the layout of Amazon-FMR/Ergo, which the plugin loads. The experts are drawn as random MXFP4
  codes and turned into the BF16 tensors by transformers' `convert_moe_packed_tensors`, so both directories hold the
  same values exactly.

Tensor dtypes follow the released checkpoint (`release_dtype`). Both directories get the released config.json with only
the sizes shrunk (`TINY`); the MXFP4 one keeps its quantization_config.
"""

import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

MODEL = os.environ.get("MODEL", "/lus/flare/projects/ModCon/ogokdemir/models/Ergo")
# config.json of Amazon-FMR/Ergo (as in tests/test_config.py); the checkpoint's own is used when it is present.
RELEASED_CONFIG = {
    "architectures": ["ErgoForCausalLM"], "bos_token_id": 2, "eos_token_id": 1,
    "first_dense_intermediate_size": 32768, "global_attention_every_n_layers": 4,
    "global_attention_scale": None, "head_dim": 128, "hidden_size": 8192, "intermediate_size": 4096,
    "local_attention_window": 512, "max_position_embeddings": 1048576, "model_flavor": "55b",
    "model_type": "ergo", "moe_expert_output_rms_norm": True, "moe_intermediate_size": 4096,
    "moe_latent_size": 0, "moe_load_balance_strategy": "deepseek",
    "moe_routed_scaling_factor": 2.8284271247461903, "moe_routing_method": "sigmoid_topk",
    "num_attention_heads": 64, "num_dense_blocks": 1, "num_experts": 256, "num_experts_per_tok": 8,
    "num_hidden_layers": 64, "num_key_value_heads": 8, "pad_token_id": 0,
    "quantization_config": {"quant_method": "mxfp4"}, "rms_norm_eps": 1e-12, "rope_theta": 1000000.0,
    "shared_intermediate_size": 8192, "source_tp_size": 1, "tie_word_embeddings": False,
    "torch_dtype": "bfloat16", "vocab_size": 262144}
# Every matrix non-square where Hugging Face allows it (it derives head_dim = hidden / heads, so wo stays square), the
# window shorter than the test input, and layers 3 and 7 global.
TINY = {"vocab_size": 512, "hidden_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
        "num_hidden_layers": 8, "first_dense_intermediate_size": 192, "intermediate_size": 64,
        "moe_intermediate_size": 64, "shared_intermediate_size": 96, "num_experts": 16, "num_experts_per_tok": 4,
        "local_attention_window": 8, "max_position_embeddings": 64}


def released_config() -> dict:
    path = os.path.join(MODEL, "config.json")
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return dict(RELEASED_CONFIG)


def tiny_config(**overrides) -> dict:
    return {**released_config(), **TINY, **overrides}


def release_dtype(name: str) -> torch.dtype:
    """The dtype of a tensor in Amazon-FMR/Ergo-bf16: FP32 embeddings, norms, residual and expert-norm scales and router
    bias, BF16 everything else (test_mxfp4_dequant.py checks this rule against the real checkpoint's headers)."""
    fp32 = (name == "tok_embeddings.weight" or name.endswith(("norm.weight", ".scale", ".router_bias")))
    return torch.float32 if fp32 else torch.bfloat16


def _bf16_exact(t: torch.Tensor) -> torch.Tensor:
    return t.bfloat16().float()


def _codes(g, num_experts, out_dim, in_dim):
    """Random MXFP4 codes [E, out, in/2] and E8M0 scales [E, out, in/32] around 1/sqrt(in)."""
    q = torch.randint(0, 256, (num_experts, out_dim, in_dim // 2), generator=g, dtype=torch.uint8)
    base = 127 - round(0.5 * torch.log2(torch.tensor(float(in_dim))).item()) - 1
    s = torch.randint(base - 2, base + 2, (num_experts, out_dim, in_dim // 32), generator=g).to(torch.uint8)
    return q, s


@torch.no_grad()
def randomize(model, seed: int) -> dict[str, torch.Tensor]:
    """Give every parameter and the router bias random values (no ones or zeros that would hide a misplaced weight),
    BF16-exact where the release stores BF16. The routed experts come from random MXFP4 codes; returns those codes by
    their checkpoint names."""
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    g = torch.Generator().manual_seed(seed)
    randn = lambda *s: torch.randn(*s, generator=g)
    codes: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if name.endswith(("experts.up_proj", "experts.down_proj")):
            layer = name.split(".")[2]
            proj = name.rsplit(".", 1)[-1]
            E, in_dim, out_dim = p.shape  # Hugging Face's experts are [E, in, out]
            q, s = _codes(g, E, out_dim, in_dim)
            key = f"layers.{layer}.feed_forward.{proj}"
            codes[key], codes[key + "_scale"] = q, s
            p.copy_(convert_moe_packed_tensors(q.view(E, out_dim, in_dim // 32, 16), s, dtype=torch.float32))
        elif name == "model.embed_tokens.weight":
            p.copy_(randn(*p.shape))
        elif name.endswith("residual_gate.weight"):
            v = 2 * randn(*p.shape)
            v[:4] = torch.tensor([12.0, 20.0, -12.0, 0.999])  # sigmoid saturates; both sides of the stable form's 1.0
            p.copy_(v)
        elif "norm" in name:  # every RMSNorm weight, the per-expert norms included
            p.copy_(0.5 + torch.rand(*p.shape, generator=g))
        elif name.endswith("mlp.gate.linear.weight"):
            p.copy_(_bf16_exact(3 * randn(*p.shape) / p.shape[1] ** 0.5))
        else:  # linear weights [out, in]
            p.copy_(_bf16_exact(randn(*p.shape) / p.shape[1] ** 0.5))
    for name, b in model.named_buffers():
        if name.endswith("e_score_correction_bias"):
            b.copy_(0.1 * randn(*b.shape))
    return codes


def build(root: Path, seed: int = 0, **overrides) -> dict:
    """Write root/bf16 and root/mxfp4 for a random tiny Ergo. Returns their paths and the config.json dict."""
    from transformers import ErgoConfig, ErgoForCausalLM

    root = Path(root)
    cfg = tiny_config(**overrides)
    bf16_dir, mxfp4_dir = root / "bf16", root / "mxfp4"
    bf16_dir.mkdir(parents=True, exist_ok=True)
    mxfp4_dir.mkdir(parents=True, exist_ok=True)
    bf16_cfg = {k: v for k, v in cfg.items() if k != "quantization_config"}
    (bf16_dir / "config.json").write_text(json.dumps(bf16_cfg))
    (mxfp4_dir / "config.json").write_text(json.dumps(cfg))

    torch.manual_seed(seed)
    model = ErgoForCausalLM(ErgoConfig.from_pretrained(bf16_dir)).float()
    codes = randomize(model, seed)
    model.save_pretrained(bf16_dir)  # Hugging Face's reverse conversion: the published names and layouts
    (bf16_dir / "config.json").write_text(json.dumps(bf16_cfg))  # the released config.json, not HF's serialization
    tensors = {k: v.to(release_dtype(k)).contiguous() for k, v in load_file(bf16_dir / "model.safetensors").items()}
    save_file(tensors, bf16_dir / "model.safetensors", metadata={"format": "pt"})

    for key in list(tensors):
        if key in codes:  # the expert stacks: MXFP4 codes and scales instead of BF16
            tensors[key], tensors[key + "_scale"] = codes[key], codes[key + "_scale"]
    half = cfg["num_hidden_layers"] // 2
    shard = lambda k: 1 if k.startswith("layers.") and int(k.split(".")[1]) < half else 2
    weight_map = {}
    for n in (1, 2):
        fname = f"model-0000{n}-of-00002.safetensors"
        part = {k: v for k, v in tensors.items() if shard(k) == n}
        save_file(part, mxfp4_dir / fname, metadata={"format": "pt"})
        weight_map.update({k: fname for k in part})
    total = sum(v.numel() * v.element_size() for v in tensors.values())
    (mxfp4_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}))
    return {"bf16": bf16_dir, "mxfp4": mxfp4_dir, "config": cfg, "model": model}
