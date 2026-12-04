"""Layer 0 of the real checkpoint (the dense ReLU^2 MLP, local attention with RoPE, the real norms and residual gates)
through transformers' modules, built as scripts/hf_reference_logits.py builds them on the node, and through the replay
of the plugin (ergo_mirror), both in FP32 on CPU: ~5 GB of RAM, ~10 s.

An MoE layer does not fit a login node this way: transformers' module holds all 256 experts, ~35 GB in BF16. The node
script compares those, end to end.
"""
import importlib.util
import os
from pathlib import Path

import pytest

pytest.importorskip("transformers.models.ergo.modeling_ergo", reason="needs transformers >= 5.26.0 (Ergo)")
import torch

import ergo_mirror
import tiny_ergo

MODEL = tiny_ergo.MODEL
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
pytestmark = pytest.mark.skipif(not os.path.isfile(f"{MODEL}/model.safetensors.index.json"),
                                reason=f"needs the checkpoint at {MODEL}")


def test_real_layer0_matches_hf_fp32():
    from transformers import ErgoConfig
    from transformers.masking_utils import create_sliding_window_causal_mask
    from transformers.models.ergo import modeling_ergo as me

    spec = importlib.util.spec_from_file_location("hf_reference_logits", SCRIPTS / "hf_reference_logits.py")
    hrl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hrl)
    config = ErgoConfig.from_pretrained(MODEL, attn_implementation="sdpa", experts_implementation="eager")
    assert (config.layer_types[0], config.mlp_layer_types[0]) == ("sliding_attention", "dense")
    ids = torch.randint(0, config.vocab_size, (48,), generator=torch.Generator().manual_seed(0)).tolist()

    ckpt = hrl.Checkpoint(MODEL)
    rows = ckpt.rows("tok_embeddings.weight", ids)
    x = torch.stack([rows[i] for i in ids]).float()[None]
    layer = hrl.build_layer(ckpt, config, 0, torch.device("cpu")).float()  # BF16 weights are exact in FP32
    ckpt.close()
    position_ids = torch.arange(len(ids))[None]
    mask = create_sliding_window_causal_mask(config=config, inputs_embeds=x, attention_mask=None, cache=None,
                                             position_ids=position_ids)
    with torch.no_grad():
        hf = layer(x, attention_mask=mask, position_ids=position_ids,
                   position_embeddings=me.ErgoRotaryEmbedding(config)(x, position_ids, "sliding_attention"))[0]
    del layer

    ours = ergo_mirror.ErgoMirror(MODEL, torch.float32, layers=[0]).layer_from(0, x[0])
    rel = ((ours - hf).norm() / hf.norm()).item()
    print(f"\nreal layer 0, FP32: max abs {(ours - hf).abs().max().item():.3e}, rel (L2) {rel:.3e}")
    assert rel < 1e-5
