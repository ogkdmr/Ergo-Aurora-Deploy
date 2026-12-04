"""The nan_check call sites in moe.py and model.py, run on CPU: the XPU kernels (remap, grouped GEMM, moe_gather) are
replaced by plain-torch versions of their contracts and the layers are built without vLLM's parallel state. Off, the
instrumented code runs the same kernel calls and checks nothing; on, an injected NaN is reported at the right layer
and site. Needs vLLM importable (Aurora frameworks module); skipped elsewhere."""
import logging
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
import torch  # noqa: E402
from torch import nn  # noqa: E402

from vllm_ergo_xpu import model, moe, nan_check, ops  # noqa: E402
from vllm_ergo_xpu.nan_check import Checker  # noqa: E402

NAN = float("nan")
E, NL, K, T, H, I = 16, 4, 3, 5, 8, 6   # experts, local experts (global 4..7), top-k, tokens, hidden, intermediate
LAYER = 12
LOG = logging.getLogger("test.nan_hooks")


class Kernels:
    """torch.ops._moe_C.remap_hidden_states / moe_gather and torch.ops._xpu_C.cutlass_grouped_gemm_interface on CPU,
    after their contracts (see nan_check). The rows past the written ones are set to NaN: the garbage the code must
    never read. `calls` records (name, kwargs); `corrupt[name]` runs on a call's kwargs after it, to inject a fault."""

    def __init__(self, monkeypatch):
        self.calls, self.corrupt = [], {}
        monkeypatch.setattr(torch.ops._moe_C, "remap_hidden_states", self.remap, raising=False)
        monkeypatch.setattr(torch.ops._moe_C, "moe_gather", self.gather, raising=False)
        monkeypatch.setattr(torch.ops._xpu_C, "cutlass_grouped_gemm_interface", self.gemm, raising=False)

    def _done(self, name, kw):
        self.calls.append((name, kw))
        if name in self.corrupt:
            self.corrupt[name](kw)

    def remap(self, **kw):
        x, ids, emap = kw["hidden_states"], kw["topk_ids"], kw["expert_map"]
        out, rpe, u2p = kw["remapped_hidden_states"], kw["rows_per_expert"], kw["unpermuted_row_to_permuted_row"]
        local_e = emap[ids.long()].long()
        rpe.copy_(torch.bincount(local_e[local_e >= 0], minlength=rpe.numel()))
        nxt = (rpe.long().cumsum(0) - rpe.long()).tolist()
        u2p.fill_(-1)
        out.fill_(NAN)
        for t in range(ids.shape[0]):
            for k in range(ids.shape[1]):
                e = int(local_e[t, k])
                if e >= 0:
                    u2p[t, k], out[nxt[e]] = nxt[e], x[t]
                    nxt[e] += 1
        self._done("remap", kw)

    def gemm(self, **kw):
        a, w, d, rpe = kw["ptr_A"], kw["ptr_B"], kw["ptr_D"], kw["rows_per_expert"].tolist()
        lo = 0
        for e, n in enumerate(rpe):
            d[lo:lo + n] = (a[lo:lo + n].float() @ w[e].float().t()).to(d.dtype)
            lo += n
        d[lo:] = NAN
        self._done("gemm", kw)

    def gather(self, output, moe_output, topk_weights, u2p, num_experts):
        for t in range(u2p.shape[0]):
            for k in range(u2p.shape[1]):
                if int(u2p[t, k]) >= 0:
                    output[t] += (topk_weights[t, k] * moe_output[int(u2p[t, k])].float()).to(output.dtype)
        self._done("gather", {"output": output})


def relu2_no_mul(out, x):
    out.copy_(torch.relu(x.float()).square().to(out.dtype))


def fused_moe():
    """ErgoXpuFusedMoe without vllm_xpu_kernels: dense float expert weights the fake GEMM understands."""
    g = torch.Generator().manual_seed(0)
    emap = torch.full((E,), -1, dtype=torch.int32)
    emap[4:4 + NL] = torch.arange(NL, dtype=torch.int32)
    k = object.__new__(moe.ErgoXpuFusedMoe)
    k.impl = SimpleNamespace(n_experts_per_token=K, num_experts=NL, expert_map=emap, total_experts_num=E,
                             local_experts_num=NL, inter_size=I // 2, inter_size_scale=2,
                             w13=torch.randn(NL, I, H, generator=g) / 3, gemm1_wei_scales=None,
                             w2=torch.randn(NL, H, I, generator=g) / 3, gemm2_wei_scales=None, act_func=relu2_no_mul)
    k.norm_scale, k.eps, k.layer_id = torch.rand(NL, H, generator=g) + 0.5, 1e-6, LAYER
    return k


def moe_inputs():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(T, H, generator=g).bfloat16()
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)]).int()
    ids[1] = torch.tensor([4, 5, 6])    # all local
    ids[2] = torch.tensor([0, 1, 2])    # none local
    return x, torch.rand(T, K, generator=g), ids


@pytest.fixture
def kernels(monkeypatch):
    monkeypatch.setattr(ops, "USE_TRITON", False)          # the torch path: no triton on CPU
    monkeypatch.setattr(model, "residual_norm", ops.residual_norm_torch)
    return Kernels(monkeypatch)


@pytest.fixture
def on(monkeypatch, caplog):
    """ERGO_NAN_CHECK=1 for this test, with a fresh checker (tp=3) that logs to caplog."""
    caplog.set_level(logging.INFO, logger=LOG.name)
    c = Checker(pp_rank=0, tp_rank=3, replay=False, log=LOG)
    monkeypatch.setattr(nan_check, "ENABLED", True)
    monkeypatch.setattr(nan_check, "_checker", c)
    c.begin_pass(torch.arange(100, 100 + T))
    return c


def errors(caplog):
    return "\n".join(r.getMessage() for r in caplog.records if r.levelno == logging.ERROR)


def no_isfinite(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("torch.isfinite called with ERGO_NAN_CHECK off")
    monkeypatch.setattr(torch, "isfinite", boom)


# ---- off: the same kernel calls, no checks ---------------------------------------------------------------------
def test_off_the_moe_runs_the_same_kernel_calls_and_checks_nothing(kernels, monkeypatch, caplog):
    with monkeypatch.context() as off:
        off.setattr(nan_check, "ENABLED", False)
        no_isfinite(off)
        out_off = fused_moe()(*moe_inputs())
    assert [name for name, _ in kernels.calls] == ["remap", "gemm", "gemm", "gather"]
    kernels.calls.clear()
    monkeypatch.setattr(nan_check, "ENABLED", True)
    monkeypatch.setattr(nan_check, "_checker", Checker(replay=True, log=LOG))
    out_on = fused_moe()(*moe_inputs())
    assert torch.equal(out_on, out_off) and not caplog.records
    # on, with replays: each GEMM and the gather run twice; the forward pass keeps the first run's results
    assert [name for name, _ in kernels.calls] == ["remap", "gemm", "gemm", "gemm", "gemm", "gather", "gather"]


def test_off_attention_and_the_decoder_layer_check_nothing(kernels, monkeypatch):
    layer = decoder_layer(attention())
    args = (torch.arange(T), torch.randn(T, H), torch.randn(T, H).bfloat16(), torch.ones(H))
    with monkeypatch.context() as off:
        off.setattr(nan_check, "ENABLED", False)
        no_isfinite(off)
        out_off = layer(*args)
    monkeypatch.setattr(nan_check, "ENABLED", True)
    monkeypatch.setattr(nan_check, "_checker", Checker(replay=True, log=LOG))
    out_on = layer(*args)
    assert all(torch.equal(a, b) for a, b in zip(out_on, out_off))


# ---- on: MoE sites ---------------------------------------------------------------------------------------------
def test_a_nan_from_gemm2_is_reported_at_its_layer_site_token_and_routes(kernels, on, caplog):
    x, w, ids = moe_inputs()
    kern = fused_moe()
    gemms = []

    def poison_second_gemm(kw):
        gemms.append(kw)
        if len(gemms) == 2:
            kw["ptr_D"][kw["rows_per_expert"].tolist()[0]] = NAN   # the first row of local expert 1: written rows

    kernels.corrupt["gemm"] = poison_second_gemm
    kern(x, w, ids)
    text = errors(caplog)
    assert f"first non-finite value of forward pass 1 (5 tokens, positions 100..104): layer={LAYER} site=moe.gemm2 " \
           "pp=0 tp=3" in text
    u2p = kern._routes.unperm_to_perm
    row = kern._routes.rows_per_expert.tolist()[0]
    (t, k), = (u2p == row).nonzero().tolist()
    assert f"permuted row {row}: routes (token, k) [({t}, {k})], local expert 1" in text
    assert f"token {t}: topk_ids {ids[t].tolist()}" in text and f"tokens [{t}] at positions [{100 + t}]" in text
    assert "input act" in text and "NaN first appears at moe.gemm2: its inputs are finite" in text
    assert "site=moe.remap" not in text and "site=moe.gemm1" not in text   # garbage past the written rows is ignored


def test_a_duplicate_remap_row_is_reported_and_stops_the_moe_before_its_gemms(kernels, on, caplog):
    def race(kw):
        u2p = kw["unpermuted_row_to_permuted_row"]
        u2p[1, 1] = u2p[1, 0]   # token 1: experts 4 and 5, two segments, one row

    kernels.corrupt["remap"] = race
    with pytest.raises(RuntimeError, match=f"remap bookkeeping invalid at layer={LAYER} site=moe.remap"):
        fused_moe()(*moe_inputs())
    assert [name for name, _ in kernels.calls] == ["remap"]   # no GEMM or gather got the bad bookkeeping
    text = errors(caplog)
    assert f"remap bookkeeping invalid in forward pass 1 (5 tokens, positions 100..104): layer={LAYER} " \
           "site=moe.remap pp=0 tp=3" in text
    assert "'duplicates': 1, 'unhit': 1, 'wrong_segment': 1" in text
    assert "route (token 1, k 1): expert 5, local expert 1" in text


def test_replay_mode_reruns_the_same_gemm_and_catches_a_one_off_fault(kernels, on, caplog):
    on.replay_all = True
    count = []

    def flaky(kw):   # only the forward pass's own GEMM2 (the 2nd GEMM call) is wrong: a lost tile
        count.append(1)
        if len(count) == 3:
            kw["ptr_D"][0, :4] += 1.0

    kernels.corrupt["gemm"] = flaky
    fused_moe()(*moe_inputs())
    gemms = [kw for name, kw in kernels.calls if name == "gemm"]
    assert len(gemms) == 5   # GEMM1 and its rerun, GEMM2, its rerun and the third run after the mismatch
    for first, rerun in ((gemms[0], gemms[1]), (gemms[2], gemms[3])):
        assert first.keys() == rerun.keys()
        assert all(first[k] is rerun[k] or first[k] == rerun[k] for k in first if k != "ptr_D")
        assert first["ptr_D"] is not rerun["ptr_D"]
    text = errors(caplog)
    assert f"nondeterministic kernel output in forward pass 1 (5 tokens, positions 100..104): layer={LAYER} " \
           "site=moe.gemm2 pp=0 tp=3" in text
    assert "a third run matches the rerun (the forward pass used the odd one)" in text


def test_a_nan_only_in_the_torch_paths_gather_replay_is_a_mismatch_not_a_forward_failure(kernels, on, caplog,
                                                                                          monkeypatch):
    """The replay of the torch path's gather reruns _norm_gather, check and all: its checks must not count as the
    forward pass's. A NaN that only the replay's norm makes is a nondeterministic gather, not a NaN in the pass."""
    on.replay_all = True
    norms = []

    def flaky_norm(x, w, eps):
        norms.append(1)
        y = moe.ops.rms_norm(x, w, eps)
        if len(norms) == 2:   # the gather's replay, not the forward pass
            y[0, 0] = NAN
        return y

    monkeypatch.setattr(moe, "rms_norm", flaky_norm)
    fused_moe()(*moe_inputs())
    text = errors(caplog)
    assert "first non-finite" not in text and not on.skip
    assert f"nondeterministic kernel output in forward pass 1 (5 tokens, positions 100..104): layer={LAYER} " \
           "site=moe.expert_norm_gather pp=0 tp=3" in text
    assert "a third run matches the first (the rerun was the odd one)" in text


def test_nan_router_logits_are_reported_at_the_router(kernels, on, caplog):
    m = object.__new__(moe.ErgoMoE)
    nn.Module.__init__(m)
    m.layer_id, m.tp_size, m.top_k, m.scaling, m.num_experts = LAYER, 1, K, 2.0, E
    m.gate_weight = torch.randn(E, H).bfloat16()
    m.gate_weight[9] = NAN
    m.router_bias = torch.zeros(E)
    m.route(moe_inputs()[0])
    text = errors(caplog)
    assert f"layer={LAYER} site=moe.router_logits pp=0 tp=3" in text
    assert f"logits ({T}, {E}) float32: {T} non-finite ({T} nan, 0 inf) in {T} of {T} rows" in text
    assert "row 0 has 1 in cols 9..9" in text and "NaN first appears at moe.router_logits: its inputs are finite" in text


# ---- on: attention and the residual stream ---------------------------------------------------------------------
D, NH, NKV = 4, 2, 1


def attention(attn=None):
    a = object.__new__(model.ErgoAttention)
    nn.Module.__init__(a)
    a.layer_id, a.head_dim, a.eps, a.nh, a.nkv = LAYER, D, 1e-6, NH, NKV
    a.q_size, a.kv_size = NH * D, NKV * D
    a.q_norm_weight, a.k_norm_weight = torch.ones(D), torch.ones(D)
    a.rope = ops.InterleavedRope(D, 1e4, 256)
    w = torch.randn((NH + 2 * NKV) * D, H) / 3
    a.wqkv = lambda x: ((x.float() @ w.t()).bfloat16(), None)
    a.attn = attn or (lambda q, k, v: q.clone())
    wo = torch.randn(H, NH * D) / 3
    a.wo = lambda o: ((o.float() @ wo.t()).bfloat16(), None)
    return a


def decoder_layer(attn, ffn=None):
    layer = object.__new__(model.ErgoDecoderLayer)
    nn.Module.__init__(layer)
    layer.layer_id, layer.eps, layer.dtype, layer.is_moe = LAYER, 1e-6, torch.bfloat16, False
    layer.attention = attn
    layer.feed_forward = ffn or (lambda x: x.clone())
    layer.post_attention_norm_weight = layer.ffn_norm_weight = layer.post_ffn_norm_weight = torch.ones(H)
    coef = ops.residual_coefficients(torch.zeros(H))
    layer._coefs = (coef, coef)
    return layer


def test_a_nan_q_norm_weight_is_reported_at_qk_norm_rope(kernels, on, caplog):
    a = attention()
    a.q_norm_weight[1] = NAN
    a(torch.arange(T), torch.randn(T, H).bfloat16())
    text = errors(caplog)
    assert f"first non-finite value of forward pass 1 (5 tokens, positions 100..104): layer={LAYER} " \
           "site=attn.qk_norm_rope pp=0 tp=3" in text
    # element 1 of each head, and element 0 that RoPE rotates with it
    assert f"q ({T}, {NH * D}) bfloat16: {T * NH * 2} non-finite" in text and f"k ({T}, {D}) bfloat16: finite" in text
    assert "NaN first appears at attn.qk_norm_rope: its inputs are finite" in text


def test_a_nan_from_the_attention_kernel_is_reported_with_the_kv_cache_scan(kernels, on, caplog):
    def kernel(q, k, v):
        o = q.clone()
        o[3, 2] = NAN
        return o

    a = attention(kernel)
    a(torch.arange(T), torch.randn(T, H).bfloat16())
    text = errors(caplog)
    assert f"layer={LAYER} site=attn.core pp=0 tp=3" in text and "first rows [3]" in text
    assert "tokens [3] at positions [103]" in text and "KV cache: not bound to this layer" in text
    assert "NaN first appears at attn.core: its inputs are finite (attention also reads the KV cache" in text


def test_a_nan_entering_the_residual_stream_points_upstream(kernels, on, caplog):
    residual = torch.randn(T, H)
    residual[4, 0] = NAN   # arrives from the previous layer (or pipeline stage)
    decoder_layer(attention())(torch.arange(T), residual, torch.randn(T, H).bfloat16(), torch.ones(H))
    text = errors(caplog)
    assert f"layer={LAYER} site=residual_norm.attn pp=0 tp=3" in text
    assert "came from upstream of residual_norm.attn: input residual_in is already non-finite" in text


class StatefulAttention:
    """A stand-in for vLLM's Attention: like it, each call writes this step's K into its KV cache, then it returns q.
    With `nan_first`, the first call writes NaN into the cache and returns a NaN row: a faulty first write."""

    def __init__(self, nan_first=False):
        self.kv_cache = torch.zeros(4, T, NKV * D)
        self.calls, self.nan_first = 0, nan_first

    def __call__(self, q, k, v):
        self.calls += 1
        faulty = self.nan_first and self.calls == 1
        self.kv_cache[0] = NAN if faulty else k.float()
        o = q.clone()
        if faulty:
            o[2, 1] = NAN
        return o


def test_attention_runs_once_per_forward_even_with_replays(kernels, on, caplog):
    """The attention op writes the KV cache, so a rerun would overwrite the first write: it is never replayed."""
    on.replay_all = True
    a = attention(StatefulAttention())
    a(torch.arange(T), torch.randn(T, H).bfloat16())
    assert a.attn.calls == 1 and not errors(caplog)


def test_a_faulty_kv_write_is_scanned_as_written(kernels, on, caplog):
    """A report scans the KV cache as the failing step left it, and nothing reruns the op to overwrite it."""
    a = attention(StatefulAttention(nan_first=True))
    a(torch.arange(T), torch.randn(T, H).bfloat16())
    text = errors(caplog)
    assert f"layer={LAYER} site=attn.core pp=0 tp=3" in text
    assert f"KV cache (4, {T}, {NKV * D}) torch.float32: {T * NKV * D} non-finite values" in text
    assert a.attn.calls == 1 and int(torch.isnan(a.attn.kv_cache).sum()) == T * NKV * D
