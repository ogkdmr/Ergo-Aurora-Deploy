"""Fused Triton kernels (triton_ops.py) vs. the eager torch ops they replace.
Needs one XPU tile; shapes are Ergo's per-rank shapes at TP=4."""
import pytest

pytest.importorskip("triton", reason="needs triton-xpu (Aurora frameworks module)")
import torch

from vllm_ergo_xpu import ops, triton_ops

dev = "xpu"
H, D, NH, NKV, E, K = 8192, 128, 16, 2, 256, 8
EPS = 1e-12
pytestmark = pytest.mark.skipif(not torch.xpu.is_available(), reason="needs XPU")


def close(a, b, rtol):
    a, b = a.float(), b.float()
    err = ((a - b).norm() / b.norm().clamp_min(1e-30)).item()
    assert err < rtol, f"rel err {err:.3e} >= {rtol}"


@pytest.mark.parametrize("T", [1, 7, 256])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("has_next", [True, False])
def test_residual_norm(T, shared, has_next):
    g = torch.Generator(device=dev).manual_seed(T)
    r = lambda *s, dt=torch.float32: torch.randn(*s, generator=g, device=dev).to(dt)
    branch, res = r(T, H, dt=torch.bfloat16), r(T, H) * 4
    post_w, next_w = r(H).abs(), r(H).abs()
    bc, rc = ops.residual_coefficients(r(H))
    sh, ss = (r(T, H, dt=torch.bfloat16), r(H).abs()) if shared else (None, None)
    args = (branch, res, post_w, bc, rc, next_w if has_next else None, EPS, torch.bfloat16)
    r_ref, n_ref = ops.residual_norm_torch(*args, shared=sh, shared_scale=ss)
    r_tri, n_tri = triton_ops.residual_norm(*args, shared=sh, shared_scale=ss)
    close(r_tri, r_ref, 1e-5)
    if has_next:
        close(n_tri, n_ref, 5e-3)
    else:
        assert n_tri is None and n_ref is None


@pytest.mark.parametrize("T", [1, 5, 300])
@pytest.mark.parametrize("rope", [True, False])
def test_qk_norm_rope(T, rope):
    g = torch.Generator(device=dev).manual_seed(T)
    qkv = torch.randn(T, (NH + 2 * NKV) * D, generator=g, device=dev).bfloat16() * 3
    qw = torch.rand(D, generator=g, device=dev) + 0.5
    kw = torch.rand(D, generator=g, device=dev) + 0.5
    pos = torch.randint(0, 4096, (T,), generator=g, device=dev)
    R = ops.InterleavedRope(D, 1e6, 4096) if rope else None
    # torch reference (same as ErgoAttention._qk_norm_rope torch path)
    q = ops.rms_norm(qkv[:, :NH * D].reshape(T, NH, D), qw, EPS)
    k = ops.rms_norm(qkv[:, NH * D:(NH + NKV) * D].reshape(T, NKV, D), kw, EPS)
    if R:
        q, k = R(pos, q), R(pos, k)
    cos, sin = R.tables(dev) if R else (None, None)
    qt, kt = triton_ops.qk_norm_rope(qkv, NH, NKV, D, qw, kw, EPS, pos, cos, sin)
    assert qt.is_contiguous() and kt.is_contiguous()
    close(qt, q.reshape(T, -1), 5e-3)
    close(kt, k.reshape(T, -1), 5e-3)


@pytest.mark.parametrize("T", [1, 33, 512])
def test_route(T):
    g = torch.Generator(device=dev).manual_seed(T)
    logits = torch.randn(T, E, generator=g, device=dev) * 2
    bias = torch.randn(E, generator=g, device=dev) * 0.1
    scaling = 2.8284271247461903
    scores = torch.sigmoid(logits)
    _, ids = torch.topk(scores + bias, K, dim=-1)
    w = scores.gather(1, ids)
    w = w / w.sum(-1, keepdim=True) * scaling
    wt, it = triton_ops.route(logits, bias, K, scaling)
    assert it.dtype == torch.int32
    # same expert set per token (order may differ)
    assert torch.equal(it.sort(-1).values.long(), ids.sort(-1).values)
    perm_ref, perm_tri = ids.argsort(-1), it.long().argsort(-1)
    close(wt.gather(1, perm_tri), w.gather(1, perm_ref), 1e-6)
