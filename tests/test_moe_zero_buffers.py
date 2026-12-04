"""ERGO_ZERO_MOE_BUFFERS=1 (ops.ZERO_MOE_BUFFERS): ErgoXpuFusedMoe allocates both grouped GEMMs' outputs with
torch.zeros, so a row the GEMM does not write reads as 0 rather than stale memory (an A/B switch for the NaN hunt of
job 9159870). Off by default: GEMM1's output and, on the Triton path, GEMM2's stay torch.empty. The real
ErgoXpuFusedMoe.__call__ runs on CPU against fake XPU ops that record each output buffer as the GEMM receives it;
the fakes write only the rows of local routes, as the kernel does. Needs vLLM to import moe.py."""
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
import torch

from vllm_ergo_xpu import ops

T, K, E, E_LOCAL, H, I = 5, 2, 8, 4, 64, 32


def fake_ops(monkeypatch):
    """remap / grouped GEMM / gather with the XPU kernels' contract, in torch. Returns, per GEMM call, whether its
    output buffer was all zeros on entry."""
    seen = []

    def remap(hidden_states, hidden_states_scales, remapped_hidden_states, remapped_hidden_states_scales,
              expert_map, rows_per_expert, unpermuted_row_to_permuted_row, topk_ids, total_experts_num,
              local_experts_num):
        local = expert_map[topk_ids.long()]
        routes = sorted((int(local[t, j]), t, j) for t in range(T) for j in range(K) if local[t, j] >= 0)
        unpermuted_row_to_permuted_row.fill_(-1)
        for row, (e, t, j) in enumerate(routes):  # rows grouped by local expert, in order
            remapped_hidden_states[row] = hidden_states[t]
            unpermuted_row_to_permuted_row[t, j] = row
            rows_per_expert[e] += 1

    def gemm(ptr_A, ptr_A_scale, ptr_B, ptr_B_scale, ptr_bias, ptr_D, rows_per_expert, N, K, num_experts):
        seen.append(bool((ptr_D == 0).all()))
        ptr_D[: int(rows_per_expert.sum())] = 1.0  # the local routes' rows only

    def gather(output, gemm2_out, topk_weights, unperm, num_experts):
        output.zero_()

    monkeypatch.setattr(torch.ops._moe_C, "remap_hidden_states", remap, raising=False)
    monkeypatch.setattr(torch.ops._moe_C, "moe_gather", gather, raising=False)
    monkeypatch.setattr(torch.ops._xpu_C, "cutlass_grouped_gemm_interface", gemm, raising=False)
    from vllm_ergo_xpu import triton_ops

    monkeypatch.setattr(triton_ops, "expert_norm_gather", lambda *a, **k: torch.zeros(T, H, dtype=torch.bfloat16))
    return seen


def run_moe(monkeypatch, zero, triton):
    from vllm_ergo_xpu.moe import ErgoXpuFusedMoe

    monkeypatch.setattr(ops, "ZERO_MOE_BUFFERS", zero)
    monkeypatch.setattr(ops, "USE_TRITON", triton)
    seen = fake_ops(monkeypatch)
    emap = torch.full((E,), -1, dtype=torch.int32)
    emap[:E_LOCAL] = torch.arange(E_LOCAL, dtype=torch.int32)
    moe = ErgoXpuFusedMoe.__new__(ErgoXpuFusedMoe)  # its __init__ needs the XPU kernel library
    moe.impl = SimpleNamespace(n_experts_per_token=K, num_experts=E_LOCAL, expert_map=emap, total_experts_num=E,
                               local_experts_num=E_LOCAL, inter_size=I // 2, inter_size_scale=2, w13=None,
                               gemm1_wei_scales=None, w2=None, gemm2_wei_scales=None,
                               act_func=lambda out, x: out.copy_(torch.relu(x).square()))
    moe.norm_scale, moe.eps = torch.ones(E_LOCAL, H), 1e-12
    ids = torch.tensor([[0, 5], [1, 2], [6, 7], [3, 0], [4, 1]], dtype=torch.int32)  # local and remote routes
    out = moe(torch.randn(T, H).bfloat16(), torch.rand(T, K), ids)
    assert out.shape == (T, H) and len(seen) == 2
    return seen


@pytest.mark.parametrize("triton", [True, False], ids=["triton", "torch"])
def test_switch_on_zero_fills_both_gemm_outputs(monkeypatch, triton):
    assert run_moe(monkeypatch, zero=True, triton=triton) == [True, True]


def test_switch_off_keeps_the_torch_paths_zeroed_gemm2(monkeypatch):
    """Unchanged default: the torch path's gather reads every row, so its GEMM2 output is zeroed regardless."""
    assert run_moe(monkeypatch, zero=False, triton=False)[1] is True


@pytest.mark.parametrize("value, expected", [(None, False), ("0", False), ("1", True)])
def test_switch_reads_the_environment(value, expected):
    env = {k: v for k, v in os.environ.items() if k != "ERGO_ZERO_MOE_BUFFERS"}
    env["ERGO_TRITON"] = "0"
    if value is not None:
        env["ERGO_ZERO_MOE_BUFFERS"] = value
    r = subprocess.run([sys.executable, "-c", "from vllm_ergo_xpu import ops; print(ops.ZERO_MOE_BUFFERS)"],
                       capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split()[-1] == str(expected)
