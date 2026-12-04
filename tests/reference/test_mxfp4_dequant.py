"""The real checkpoint's MXFP4 routed experts, dequantized by Hugging Face transformers' routine and by ours, compared
bit for bit; and which of its tensors are quantized at all. CPU; reads 3 experts x 2 projections x 3 layers (~110 MB)
from $MODEL, and the 65 shard headers.

transformers has no loader for this layout: its MXFP4 quantizer only handles GPT-OSS's `*_blocks`/`*_scales` tensors,
and the model card sends transformers users to Amazon-FMR/Ergo-bf16. Its routine `convert_moe_packed_tensors` is fed the
checkpoint bytes as [E, out, in/32, 16] blocks and returns [E, in, out], the layout of HF's ErgoExperts parameters.
"Ours" are three readings of [E, out, in/2] FP4 + [E, out, in/32] E8M0:
- tests/test_moe.py `deq`, the reference the XPU fused-MoE kernel is tested against;
- vllm_xpu_kernels' `dequant_wei(..., "mxfp4")`, the kernel library's own reference, on the very views
  ErgoXpuFusedMoe hands its kernel;
- tests/reference/ergo_mirror.py `deq_mxfp4`, which test_hf_forward.py uses.
"""
import importlib.util
import json
import os
import struct
from pathlib import Path

import pytest

pytest.importorskip("transformers.integrations.mxfp4", reason="needs transformers with the MXFP4 integration")
import torch
from safetensors import safe_open
from transformers.integrations.mxfp4 import convert_moe_packed_tensors

import ergo_mirror
import tiny_ergo

MODEL = tiny_ergo.MODEL
REPO = Path(__file__).resolve().parents[2]
LAYERS = (1, 31, 63)  # the first MoE layer, a middle one, the last
EXPERTS = (0, 131, 255)
PROJS = ("up_proj", "down_proj")
pytestmark = pytest.mark.skipif(not os.path.isfile(f"{MODEL}/model.safetensors.index.json"),
                                reason=f"needs the checkpoint at {MODEL}")


@pytest.fixture(scope="module")
def experts():
    """{(layer, proj): (codes [3, out, in/2] u8, scales [3, out, in/32] u8)} for EXPERTS."""
    with open(f"{MODEL}/model.safetensors.index.json") as f:
        wmap = json.load(f)["weight_map"]
    out = {}
    for layer in LAYERS:
        for proj in PROJS:
            name = f"layers.{layer}.feed_forward.{proj}"
            with safe_open(f"{MODEL}/{wmap[name]}", "pt") as fh:
                q, s = (torch.cat([fh.get_slice(n)[e:e + 1] for e in EXPERTS]) for n in (name, name + "_scale"))
            out[layer, proj] = q, s
    return out


def hf_dequant(q, s, dtype):
    """transformers' convert_moe_packed_tensors, back to the checkpoint's [E, out, in]."""
    E, out_dim, half_in = q.shape
    return convert_moe_packed_tensors(q.view(E, out_dim, half_in // 16, 16), s, dtype=dtype).transpose(1, 2)


def bits(t):
    return t.contiguous().view(torch.int32)


def test_layout_and_scales(experts):
    """[E, out, in/2] codes and [E, out, in/32] scales, up_proj [I, H] and down_proj [H, I]; every scale is a finite
    power of two (E8M0 255 is NaN, which the readings below would treat differently)."""
    cfg = ergo_mirror.load_config(MODEL)
    H, I = cfg.hidden_size, cfg.moe_intermediate_size
    for (layer, proj), (q, s) in experts.items():
        out_dim, in_dim = (I, H) if proj == "up_proj" else (H, I)
        assert q.dtype == s.dtype == torch.uint8
        assert q.shape == (len(EXPERTS), out_dim, in_dim // 2) and s.shape == (len(EXPERTS), out_dim, in_dim // 32)
        assert 0 < s.min().item() and s.max().item() < 255, (layer, proj, s.min().item(), s.max().item())


def test_hf_bf16_dequant_is_exact(experts):
    """HF dequantizes to BF16 for its experts: every MXFP4 value is a BF16 number, so nothing is lost."""
    for (layer, proj), (q, s) in experts.items():
        assert torch.equal(bits(hf_dequant(q, s, torch.bfloat16).float()), bits(hf_dequant(q, s, torch.float32)))


def test_mirror_dequant_matches_hf(experts):
    for key, (q, s) in experts.items():
        assert torch.equal(bits(ergo_mirror.deq_mxfp4(q, s)), bits(hf_dequant(q, s, torch.float32))), key


def test_test_moe_reference_matches_hf(experts):
    """tests/test_moe.py `deq`, imported from the file (which needs vLLM to import)."""
    spec = importlib.util.spec_from_file_location("ergo_test_moe", REPO / "tests" / "test_moe.py")
    test_moe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(test_moe)  # skips this test where vLLM is missing
    for key, (q, s) in experts.items():
        ours = torch.stack([test_moe.deq(q[e], s[e]) for e in range(len(EXPERTS))])
        assert torch.equal(bits(ours), bits(hf_dequant(q, s, torch.float32))), key


def test_xpu_kernel_reference_matches_hf(experts):
    """The kernel library's reading of what ErgoXpuFusedMoe passes it: codes viewed as float4_e2m1fn_x2 [E, N, K/2],
    uint8 E8M0 scales [E, N, K/32] (moe.py), dequantized by vllm_xpu_kernels.moe_utils.dequant_wei."""
    moe_utils = pytest.importorskip("vllm_xpu_kernels.moe_utils", reason="needs vllm_xpu_kernels")
    for key, (q, s) in experts.items():
        ours = moe_utils.dequant_wei(q.view(torch.float4_e2m1fn_x2), s, "mxfp4")
        assert torch.equal(bits(ours), bits(hf_dequant(q, s, torch.float32))), key


def headers():
    """{tensor name: safetensors dtype string} over every shard, from the headers alone."""
    with open(f"{MODEL}/model.safetensors.index.json") as f:
        files = sorted(set(json.load(f)["weight_map"].values()))
    dtypes = {}
    for fname in files:
        with open(f"{MODEL}/{fname}", "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
        dtypes.update({k: v["dtype"] for k, v in header.items() if k != "__metadata__"})
    return dtypes


def test_only_routed_experts_are_quantized():
    """MXFP4 (U8) holds only the routed experts' up_proj/down_proj and their scales, in every MoE layer. The dense
    layer-0 MLP, the shared expert, attention, the router and the head stay BF16; embeddings, norms and scales FP32,
    the dtype rule tiny_ergo.py writes its checkpoints with."""
    cfg = ergo_mirror.load_config(MODEL)
    dtypes = headers()
    assert len(dtypes) == 1275
    quantized = {k for k, d in dtypes.items() if d == "U8"}
    expected = {f"layers.{i}.feed_forward.{p}{s}" for i in range(cfg.num_hidden_layers) if cfg.is_moe_layer(i)
                for p in PROJS for s in ("", "_scale")}
    assert quantized == expected
    released = {"BF16": torch.bfloat16, "F32": torch.float32}
    assert {k: released[d] for k, d in dtypes.items() if k not in quantized} == \
        {k: tiny_ergo.release_dtype(k) for k in dtypes if k not in quantized}
