"""ErgoXpuFusedMoe (XPU MXFP4 grouped GEMMs + per-expert norm + EP map) vs. a
pure-torch MXFP4 reference on real layer-1 weights. One XPU tile; reads ~2.3 GB
per EP rank from the checkpoint ($MODEL)."""
import json
import os

import pytest

pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
import torch
from safetensors import safe_open

from vllm_ergo_xpu import ops
from vllm_ergo_xpu.moe import ErgoXpuFusedMoe
from vllm_ergo_xpu.ops import relu2, rms_norm

M = os.environ.get("MODEL", "/lus/flare/projects/ModCon/ogokdemir/models/Ergo")
L, EP_SIZE, T, K, E = 1, 4, 37, 8, 256
dev = "xpu"
pytestmark = pytest.mark.skipif(not (torch.xpu.is_available() and os.path.isdir(M)),
                                reason="needs XPU and the Ergo checkpoint")
FP4 = [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6]


def deq(q, s):
    """[out, in/2] u8 FP4 (low nibble first) + [out, in/32] E8M0 -> fp32."""
    lut = torch.tensor(FP4, device=q.device)
    v = torch.stack([lut[(q & 0xF).long()], lut[(q >> 4).long()]], -1).flatten(-2)
    return v * torch.exp2(s.float() - 127).repeat_interleave(32, -1)


@pytest.fixture(scope="module", params=range(EP_SIZE), ids=lambda r: f"ep{r}")
def experts(request):
    rank = request.param
    nl = E // EP_SIZE
    lo = rank * nl
    idx = json.load(open(f"{M}/model.safetensors.index.json"))["weight_map"]
    pre = f"layers.{L}.feed_forward."
    W = {}
    for n in ["up_proj", "up_proj_scale", "down_proj", "down_proj_scale",
              "expert_output_norm.scale"]:
        with safe_open(f"{M}/{idx[pre + n]}", "pt") as f:
            W[n] = f.get_slice(pre + n)[lo:lo + nl].to(dev).contiguous()
    return rank, lo, nl, W


@pytest.mark.parametrize("use_triton", [False, True], ids=["torch", "triton"])
def test_moe_matches_reference(experts, use_triton, monkeypatch):
    monkeypatch.setattr(ops, "USE_TRITON", use_triton)
    rank, lo, nl, W = experts
    torch.manual_seed(0)
    x = (torch.randn(T, 8192, device=dev) * 0.5).bfloat16()
    ids = torch.stack([torch.randperm(E, device=dev)[:K] for _ in range(T)]).int()
    ids[0] = torch.arange(lo, lo + K, device=dev)  # all routes local
    ids[1] = torch.arange((lo + nl) % E, (lo + nl) % E + K, device=dev)  # none local
    w = torch.rand(T, K, device=dev)
    emap = torch.full((E,), -1, dtype=torch.int32, device=dev)
    emap[lo:lo + nl] = torch.arange(nl, dtype=torch.int32, device=dev)
    eps = 1e-12
    kern = ErgoXpuFusedMoe(W["up_proj"], W["up_proj_scale"], W["down_proj"],
                           W["down_proj_scale"], K, emap, W["expert_output_norm.scale"], eps)
    out = kern(x, w, ids).float()

    ref = torch.zeros(T, 8192, device=dev)
    for t in range(T):
        for j in range(K):
            e = ids[t, j].item() - lo
            if not 0 <= e < nl:
                continue
            h = relu2(x[t].float() @ deq(W["up_proj"][e], W["up_proj_scale"][e]).t())
            y = (h.bfloat16().float() @ deq(W["down_proj"][e], W["down_proj_scale"][e]).t())
            y = rms_norm(y.bfloat16(), W["expert_output_norm.scale"][e], eps)
            ref[t] += w[t, j] * y.bfloat16().float()
    rel = ((out - ref).norm() / ref.norm()).item()
    assert out[1].abs().max().item() == 0.0, "token with no local routes must be 0"
    assert rel < 2e-2, f"rel err {rel:.3e}"
