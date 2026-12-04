"""Plain-torch Ergo ops (ops.py) against float64 transcriptions of the formulas. CPU only.
Without triton (e.g. in CI), run with ERGO_TRITON=0: ops.py imports the Triton kernels by default."""
import math

import pytest

pytest.importorskip("torch")
import torch

from vllm_ergo_xpu import ops


def test_residual_coefficients_match_float64():
    """Gated residual sigmoid(s)·branch + sqrt(1 − sigmoid(s)²)·residual. Above s ≈ 16, sigmoid(s) rounds
    to 1 in FP32 and the naive sqrt(1 − sigmoid(s)²) collapses to 0; the stable form must not."""
    scale = torch.linspace(-30.0, 30.0, 601)  # FP32, like the checkpoint's residual scales
    s, r = ops.residual_coefficients(scale)
    assert s.dtype == r.dtype == torch.float32
    x = scale.double()
    torch.testing.assert_close(s.double(), torch.sigmoid(x), rtol=1e-6, atol=0)
    # 1 − sigmoid(x)² = sigmoid(−x)·(1 + sigmoid(x)), which has no cancellation at any x.
    torch.testing.assert_close(r.double(), torch.sqrt(torch.sigmoid(-x) * (1 + torch.sigmoid(x))),
                               rtol=1e-5, atol=0)


def naive_rope(x: list[float], pos: int, theta: float) -> list[float]:
    """GPT-J style RoPE of one head: rotate each adjacent pair (x[2i], x[2i+1]) by pos·theta^(−2i/d)."""
    d, out = len(x), []
    for i in range(d // 2):
        angle = pos * theta ** (-2 * i / d)
        c, s = math.cos(angle), math.sin(angle)
        out += [x[2 * i] * c - x[2 * i + 1] * s, x[2 * i + 1] * c + x[2 * i] * s]
    return out


def test_interleaved_rope_matches_naive():
    """Ergo's local layers rotate adjacent pairs (interleaved), not the two halves (NeoX)."""
    head_dim, theta = 128, 1e6
    rope = ops.InterleavedRope(head_dim, theta, max_pos=4096)
    positions = torch.tensor([0, 1, 7, 511, 4095])
    x = torch.randn(len(positions), 2, head_dim, generator=torch.Generator().manual_seed(0))
    out = rope(positions, x)
    assert out.shape == x.shape and out.dtype == torch.float32
    for t, pos in enumerate(positions.tolist()):
        for h in range(x.shape[1]):
            ref = torch.tensor(naive_rope(x[t, h].tolist(), pos, theta), dtype=torch.float64)
            torch.testing.assert_close(out[t, h].double(), ref, rtol=0, atol=1e-5)


def test_rope_tables_are_shared_by_layers_with_the_same_settings():
    """One table per (head_dim, theta, max_pos, device): 48 local layers with their own copies cost ~1 GiB per
    tile at 128K positions and ~8 GiB at 1M, all taken from the KV cache (job 9159947)."""
    a, b = ops.InterleavedRope(64, 1e6, 2048), ops.InterleavedRope(64, 1e6, 2048)
    ca, sa = a.tables(torch.device("cpu"))
    cb, sb = b.tables(torch.device("cpu"))
    assert ca.data_ptr() == cb.data_ptr() and sa.data_ptr() == sb.data_ptr()
    assert ca.shape == (2048, 32) and ca.dtype == torch.float32
    for other in (ops.InterleavedRope(64, 1e4, 2048), ops.InterleavedRope(64, 1e6, 1024),
                  ops.InterleavedRope(128, 1e6, 2048)):   # a different setting gets its own table
        c, _ = other.tables(torch.device("cpu"))
        assert c.data_ptr() != ca.data_ptr()
    x = torch.randn(3, 2, 64, generator=torch.Generator().manual_seed(1))
    pos = torch.tensor([0, 5, 2047])
    torch.testing.assert_close(a(pos, x), b(pos, x), rtol=0, atol=0)


def test_shared_rope_tables_go_with_their_last_layer():
    """A model reload with another max_model_len must not keep the old tables (512 MiB per device at 1M)."""
    import gc
    key = (64, 1e6, 3072, torch.device("cpu"))
    a, b = ops.InterleavedRope(64, 1e6, 3072), ops.InterleavedRope(64, 1e6, 3072)
    a.tables("cpu"), b.tables("cpu")
    assert key in ops._ROPE_TABLES
    del a
    gc.collect()
    assert key in ops._ROPE_TABLES   # b still uses it
    del b
    gc.collect()
    assert key not in ops._ROPE_TABLES


def test_an_indexless_accelerator_device_means_the_current_one(monkeypatch):
    """torch.device("xpu") must not share an entry with another device's tables, nor miss the indexed one."""
    from types import SimpleNamespace
    current = {"i": 1}
    monkeypatch.setattr(torch, "xpu", SimpleNamespace(current_device=lambda: current["i"]), raising=False)
    assert ops._resolved("xpu") == torch.device("xpu", 1)
    current["i"] = 0
    assert ops._resolved("xpu") == torch.device("xpu", 0)
    assert ops._resolved("xpu:3") == torch.device("xpu", 3) and ops._resolved("cpu") == torch.device("cpu")
