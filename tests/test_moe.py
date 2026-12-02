"""Check ErgoXpuFusedMoe (XPU MXFP4 kernel + per-expert norm hook + EP map)
against a pure-torch reference on real layer-1 weights. One tile."""
import json, os, sys

import torch
from safetensors import safe_open
from vllm_ergo_xpu.moe import ErgoXpuFusedMoe
from vllm_ergo_xpu.ops import relu2, rms_norm

M = os.environ.get("MODEL", "/lus/flare/projects/ModCon/ogokdemir/models/Ergo")
L, EP_SIZE, EP_RANK, T, K = 1, 4, int(sys.argv[1]) if len(sys.argv) > 1 else 1, 37, 8
dev = "xpu"
idx = json.load(open(f"{M}/model.safetensors.index.json"))["weight_map"]
pre = f"layers.{L}.feed_forward."
E = 256; nl = E // EP_SIZE; lo = EP_RANK * nl
W = {}
for n in ["up_proj", "up_proj_scale", "down_proj", "down_proj_scale", "expert_output_norm.scale"]:
    with safe_open(f"{M}/{idx[pre+n]}", "pt") as f:
        W[n] = f.get_slice(pre + n)[lo:lo + nl].to(dev).contiguous()

FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device=dev)
def deq(q, s):  # [out, in/2] u8, [out, in/32] e8m0 -> [out, in] fp32 (low nibble first)
    v = torch.stack([FP4[(q & 0xF).long()], FP4[(q >> 4).long()]], -1).flatten(-2)
    return v * torch.exp2(s.float() - 127).repeat_interleave(32, -1)

torch.manual_seed(0)
x = (torch.randn(T, 8192, device=dev) * 0.5).bfloat16()
ids = torch.stack([torch.randperm(E, device=dev)[:K] for _ in range(T)]).int()
ids[0] = torch.arange(lo, lo + K, device=dev)          # all routes local
ids[1] = torch.arange((lo + nl) % E, (lo + nl) % E + K, device=dev)  # none local
w = torch.rand(T, K, device=dev)

emap = torch.full((E,), -1, dtype=torch.int32, device=dev); emap[lo:lo + nl] = torch.arange(nl, dtype=torch.int32, device=dev)
eps = 1e-12
k = ErgoXpuFusedMoe(W["up_proj"], W["up_proj_scale"], W["down_proj"], W["down_proj_scale"], K, emap,
                    W["expert_output_norm.scale"], eps)
out = k(x, w, ids).float()

ref = torch.zeros(T, 8192, device=dev)
for t in range(T):
    for j in range(K):
        e = ids[t, j].item() - lo
        if not (0 <= e < nl): continue
        h = relu2(x[t].float() @ deq(W["up_proj"][e], W["up_proj_scale"][e]).t()).bfloat16().float()
        y = (h @ deq(W["down_proj"][e], W["down_proj_scale"][e]).t()).bfloat16()
        ref[t] += w[t, j] * rms_norm(y, W["expert_output_norm.scale"][e], eps).bfloat16().float()
rel = (out - ref).norm() / ref.norm()
cos = torch.nn.functional.cosine_similarity(out, ref, dim=-1)
nonlocal_row_zero = out[1].abs().max().item() == 0.0
print(f"ep_rank={EP_RANK} rel_err={rel.item():.4e} min_row_cos(local rows)={cos[ref.norm(dim=-1)>0].min().item():.5f} nonlocal_row_zero={nonlocal_row_zero}")
assert rel < 2e-2 and nonlocal_row_zero, "MISMATCH"
print("PASS")
