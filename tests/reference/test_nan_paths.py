"""Where could the forward pass make a NaN (job 9159870: NaN logprobs in 2 of 24 greedy chat completions, gone on the
rerun)? Crafted inputs through the plugin's torch-path ops, its router and transformers' Ergo modules. CPU.

Each candidate the coordinator listed, and what these tests pin down:
1. E8M0 scale 0xFF (NaN in the OCP MX spec): every reading of the weights turns it into inf/NaN, and 253/254 overflow
   for the large codes, so nothing guards them. The checkpoint has none: its 3.4e10 scale bytes lie in 94..126
   (2^-33..2^-1; opt-in full scan below), and all its BF16/FP32 tensors are finite.
2. Router normalization: scores are FP32 sigmoids of FP32 logits and the sum is clamped (moe.py route, triton_ops.py
   _route_kernel) or offset (HF), so selected scores that all underflow give zero weights, not 0/0.
3. RMSNorm with eps 1e-12: every norm runs in FP32, where 1e-12 is a normal number; an all-zero row stays zero. A
   finite row above ~1.8e19 overflows x^2 and normalizes to zero (silently, in HF too); only an inf or NaN input gives
   NaN. So the norms propagate non-finite values but never create them.
4. The gated residual: the stable form never takes the square root of a negative number; both forms stay finite for
   any finite scale (the release's go to +-18.6, where the naive sqrt(1 - sigmoid^2) would already be 0).
5. Attention always has the query's own key unmasked (causal, window counts the current token): no all -inf row.
"""
import importlib.util
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
import torch

import ergo_mirror
import tiny_ergo
from vllm_ergo_xpu import ops

MODEL = tiny_ergo.MODEL


def finite(t):
    return bool(torch.isfinite(t).all())


# ---- 1. E8M0 0xFF ----------------------------------------------------------------------------------------------------
def readings():
    """Every MXFP4 reading available here: ours (tests/test_moe.py `deq`, copied as ergo_mirror.deq_mxfp4), HF's
    convert_moe_packed_tensors and the XPU kernel library's reference, as [out, in] FP32."""
    out = {"ours": ergo_mirror.deq_mxfp4}
    try:
        from transformers.integrations.mxfp4 import convert_moe_packed_tensors

        out["hf"] = lambda q, s: convert_moe_packed_tensors(
            q.view(1, q.shape[0], q.shape[1] // 16, 16), s[None], dtype=torch.float32)[0].t()
    except ImportError:
        pass
    try:
        from vllm_xpu_kernels import moe_utils

        out["xpu_kernels"] = lambda q, s: moe_utils.dequant_wei(q.view(torch.float4_e2m1fn_x2), s, "mxfp4")
    except ImportError:
        pass
    return out


def test_e8m0_scales_that_overflow():
    """Every scale byte with every FP4 code: bytes <= 252 always give finite weights, 253 and 254 overflow FP32 (and
    BF16) for the large codes (6 * 2^126 > 3.4e38), 255 is non-finite in every reading. All readings agree on where.
    The checkpoint's largest byte is 126 (2^-1), from a scan of all 126 scale tensors."""
    codes = torch.cat([torch.arange(16), torch.arange(16) << 4]).to(torch.uint8)  # every code, low and high nibble
    q = codes[None].repeat(256, 1)  # row r: 32 bytes = 64 values = two 32-value blocks, both with scale byte r
    s = torch.arange(256, dtype=torch.uint8)[:, None].repeat(1, 2)
    ok = {name: torch.isfinite(deq(q, s)).all(-1) for name, deq in readings().items()}
    for name, row_ok in ok.items():
        assert bool(row_ok[:253].all()) and not bool(row_ok[253:].any()), name
    fin = {name: torch.isfinite(deq(q, s))[250:255] for name, deq in readings().items()}
    assert all(torch.equal(f, fin["ours"]) for f in fin.values())


@pytest.mark.skipif(not os.environ.get("ERGO_SCAN_CHECKPOINT"),
                    reason="opt-in (reads 68 GB of $MODEL: ~1.5 min, 15 GB of RAM): ERGO_SCAN_CHECKPOINT=1")
def test_checkpoint_has_no_overflowing_scale_or_non_finite_tensor():
    """Every E8M0 scale byte of the checkpoint is <= 252, and every BF16/FP32 tensor finite (the FP4 codes always are)."""
    spec = importlib.util.spec_from_file_location("hrl", Path(__file__).resolve().parents[2] / "scripts" /
                                                  "hf_reference_logits.py")
    hrl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hrl)
    with open(f"{MODEL}/model.safetensors.index.json") as f:
        wmap = json.load(f)["weight_map"]
    by_file = {}
    for name, fname in wmap.items():
        if not name.endswith(("up_proj", "down_proj")):
            by_file.setdefault(fname, []).append(name)
    scale_max, bad = 0, []
    with ThreadPoolExecutor(8) as pool:
        for fname, names in sorted(by_file.items()):
            for name, t in hrl.read_tensors(f"{MODEL}/{fname}", names, pool).items():
                if t.dtype == torch.uint8:
                    scale_max = max(scale_max, int(t.max()))
                elif not all(finite(c.float()) for c in t.reshape(-1).split(1 << 26)):
                    bad.append(name)
    assert scale_max <= 252 and not bad, (scale_max, bad)


# ---- 2. Router normalization -----------------------------------------------------------------------------------------
def plugin_route(x, gate, bias, top_k, scaling, monkeypatch):
    """moe.py ErgoMoE.route itself, torch path (vLLM needed only to import moe.py)."""
    moe = pytest.importorskip("vllm_ergo_xpu.moe", reason="needs vLLM to import moe.py")
    monkeypatch.setattr(ops, "USE_TRITON", False)
    me = SimpleNamespace(gate_weight=gate, router_bias=bias, top_k=top_k, scaling=scaling)
    return moe.ErgoMoE.route(me, x)


def mirror_route(x, gate, bias, top_k, scaling):
    me = SimpleNamespace(top_k=top_k, scaling=scaling,
                         w=lambda i, n: {"feed_forward.gate_weight": gate, "feed_forward.router_bias": bias}[n])
    return ergo_mirror.ErgoMirror.route(me, 0, x)


def hf_route(x, gate, bias, top_k, scaling):
    me = pytest.importorskip("transformers.models.ergo.modeling_ergo", reason="needs transformers >= 5.26.0")
    from transformers import ErgoConfig

    router = me.ErgoTopkRouter(ErgoConfig(hidden_size=gate.shape[1], num_experts=gate.shape[0],
                                          num_experts_per_tok=top_k, moe_routed_scaling_factor=scaling))
    router.linear.weight.data.copy_(gate.float())
    router.e_score_correction_bias.copy_(bias)
    _, w, ids = router(x)
    return w, ids


@pytest.mark.parametrize("logit", [-1e4, -200.0, 0.0, 200.0, 1e4])
@pytest.mark.parametrize("impl", ["plugin", "mirror", "hf"])
def test_router_weights_stay_finite(impl, logit, monkeypatch):
    """Router logits of +-1e4 (sigmoid exactly 0 or 1 in FP32): the top-8 weights are 0 or 2*sqrt(2)/8, never 0/0."""
    E, H, K, scaling = 16, 64, 8, 2 * math.sqrt(2)
    x = torch.ones(3, H, dtype=torch.bfloat16)
    gate = torch.full((E, H), logit / H, dtype=torch.bfloat16)
    bias = torch.linspace(-0.75, 0.15, E)  # the release's router_bias range
    if impl == "plugin":
        w, ids = plugin_route(x, gate, bias, K, scaling, monkeypatch)
    elif impl == "mirror":
        w, ids = mirror_route(x, gate, bias, K, scaling)
    else:
        w, ids = hf_route(x, gate, bias, K, scaling)
    assert finite(w), (impl, logit, w)
    # all scores equal: all-zero scores give zero weights, any other value scaling/K each
    expected = 0.0 if torch.sigmoid(torch.tensor(float(gate.float()[0].sum()))) == 0 else scaling / K
    torch.testing.assert_close(w.float(), torch.full_like(w.float(), expected), rtol=1e-2, atol=0)


# ---- 3. RMSNorm, eps 1e-12 -------------------------------------------------------------------------------------------
def test_rms_norm_zero_huge_and_inf_rows():
    w = torch.rand(8192) + 0.5
    zero = torch.zeros(2, 8192, dtype=torch.bfloat16)
    assert torch.equal(ops.rms_norm(zero, w, 1e-12), torch.zeros(2, 8192))  # 0 * rsqrt(1e-12) = 0
    huge = torch.full((1, 8192), 1e20)  # x^2 overflows FP32: rsqrt(inf) = 0, the row silently becomes 0
    assert torch.equal(ops.rms_norm(huge, w, 1e-12), torch.zeros(1, 8192))
    one_inf = torch.zeros(1, 8192)
    one_inf[0, 7] = float("inf")
    assert torch.isnan(ops.rms_norm(one_inf, w, 1e-12)[0, 7])  # inf * 0: the only way a norm makes NaN


def test_hf_norms_agree_on_the_edge_rows():
    me = pytest.importorskip("transformers.models.ergo.modeling_ergo", reason="needs transformers >= 5.26.0")
    norm = me.ErgoRMSNorm(64, eps=1e-12)
    for row, expect in [(torch.zeros(1, 64), torch.zeros(1, 64)), (torch.full((1, 64), 1e20), torch.zeros(1, 64))]:
        torch.testing.assert_close(norm(row), expect)
    bad = torch.zeros(1, 64)
    bad[0, 3] = float("inf")
    assert not finite(norm(bad))


def test_residual_norm_with_all_zero_branches():
    """A token whose routed experts and shared expert all return 0 (e.g. ReLU^2 of all-negative inputs): the sublayer
    boundary keeps only the gated residual."""
    H = 256
    residual = torch.randn(2, H)
    bc, rc = ops.residual_coefficients(torch.randn(H))
    out, nxt = ops.residual_norm_torch(torch.zeros(2, H, dtype=torch.bfloat16), residual, torch.rand(H), bc, rc,
                                       torch.rand(H), 1e-12, torch.bfloat16, shared=torch.zeros(2, H, dtype=torch.bfloat16),
                                       shared_scale=torch.rand(H))
    assert finite(out) and finite(nxt)
    torch.testing.assert_close(out, rc * residual)


def test_expert_norm_of_an_all_zero_expert_output():
    """The replay's experts (moe.py ErgoXpuFusedMoe semantics) with up_proj codes of zero: every route outputs 0."""
    E, H, I, K = 4, 64, 32, 2
    zero_codes = torch.zeros(E, I, H // 2, dtype=torch.uint8)
    params = {"feed_forward.w13": zero_codes, "feed_forward.w13_scale": torch.full((E, I, H // 32), 127, dtype=torch.uint8),
              "feed_forward.w2": torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8),
              "feed_forward.w2_scale": torch.full((E, H, I // 32), 120, dtype=torch.uint8),
              "feed_forward.expert_output_norm_scale": torch.rand(E, H)}
    me = SimpleNamespace(eps=1e-12, w=lambda i, n: params[n])
    x = torch.randn(3, H).bfloat16()
    ids = torch.tensor([[0, 1], [2, 3], [1, 2]], dtype=torch.int32)
    out = ergo_mirror.ErgoMirror.experts(me, 0, x, torch.rand(3, K), ids)
    assert torch.equal(out, torch.zeros_like(out))


# ---- 4. Gated residual -----------------------------------------------------------------------------------------------
def test_residual_coefficients_finite_for_any_scale():
    scale = torch.cat([torch.linspace(-1e4, 1e4, 20001), torch.tensor([-18.55, 17.83, float("inf"), -float("inf")])])
    s, r = ops.residual_coefficients(scale)
    assert finite(s) and finite(r) and bool((r >= 0).all()) and bool((r <= 1).all())
    assert r[-3] > 0  # 17.83 (a released scale): sigmoid rounds to 1.0, the naive sqrt(1 - s^2) gives 0, ours 1.9e-4
    torch.testing.assert_close(r[-3], torch.tensor(math.sqrt(2.0) * math.exp(-17.83 / 2)), rtol=1e-3, atol=0)


def test_hf_residual_gate_agrees_on_the_released_extremes():
    me = pytest.importorskip("transformers.models.ergo.modeling_ergo", reason="needs transformers >= 5.26.0")
    from transformers import ErgoConfig

    gate = me.ErgoResidualGate(ErgoConfig(hidden_size=4))
    gate.weight.data = torch.tensor([-18.55, 17.83, 10.67, -10.67])
    _, rc = ops.residual_coefficients(gate.weight.data)
    got = gate(torch.zeros(4), torch.ones(4))  # residual 1, branch 0: the residual coefficient itself
    torch.testing.assert_close(got, rc, rtol=1e-5, atol=0)


# ---- 5. Attention ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("window", [None, 1, 8])
def test_attention_never_masks_a_whole_row(window):
    """The replay of vLLM's Attention (causal, window counting the current token): even a window of one token and
    huge scores give finite outputs, as every row keeps its own key."""
    T, nh, nkv, D = 5, 4, 2, 16
    q = torch.randn(T, nh * D) * 100
    k = torch.randn(T, nkv * D) * 100
    v = torch.randn(T, nkv * D)
    o = ergo_mirror.vllm_attention(q, k, v, nh, nkv, D, D ** -0.5, window)
    assert finite(o)
    if window == 1:  # attends to itself only: output = own v (GQA: head h reads KV head h // 2)
        torch.testing.assert_close(o.view(T, nh, D), v.view(T, nkv, D).repeat_interleave(nh // nkv, 1))


# ---- the replay tool --------------------------------------------------------------------------------------------------
def test_replay_generation_on_a_tiny_checkpoint(tmp_path):
    """replay_generation.py's layer-by-layer replay, given the replay's own logprobs as the server's, agrees exactly,
    finds nothing non-finite, and leaves ergo_mirror as it found it."""
    pytest.importorskip("transformers.models.ergo.modeling_ergo", reason="needs transformers >= 5.26.0 (Ergo)")
    import replay_generation

    tiny = tiny_ergo.build(tmp_path)
    g = torch.Generator().manual_seed(4)
    prompt = torch.randint(0, tiny["config"]["vocab_size"], (11,), generator=g).tolist()
    gen = torch.randint(0, tiny["config"]["vocab_size"], (6,), generator=g).tolist()
    logits, _ = ergo_mirror.ErgoMirror(str(tiny["mxfp4"]), torch.bfloat16).forward(torch.tensor(prompt + gen[:-1]),
                                                                                  pin_shared_rounding=False)
    lp = torch.log_softmax(logits.float(), -1)[len(prompt) - 1:]
    server = (lp.gather(1, torch.tensor(gen)[:, None])[:, 0].tolist(),
              [[[i, v] for i, v in zip(*[t.tolist() for t in lp[j].topk(5)][::-1])] for j in range(len(gen))])
    saved = (ergo_mirror.linear, ergo_mirror.deq_mxfp4, ergo_mirror.ErgoMirror.experts)
    out = replay_generation.replay(str(tiny["mxfp4"]), {"p": (prompt, gen, *server)}, log=lambda *a: None)
    assert (ergo_mirror.linear, ergo_mirror.deq_mxfp4, ergo_mirror.ErgoMirror.experts) == saved
    r = out["results"]["p"]
    assert out["first_non_finite"] is None and r["finite"] and r["top1_agree"] == 1.0, out
    assert r["dlogprob_max"] < 1e-6 and len(r["per_position"]) == len(gen), r
    assert set(out["max_by_op"]) >= {"attn qkv/wo", "dense up/down", "expert up/down", "shared up/down"}
