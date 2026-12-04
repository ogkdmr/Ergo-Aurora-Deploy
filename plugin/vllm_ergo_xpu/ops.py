"""Plain-torch versions of Ergo's fused CUDA/Triton ops (fp32 math)."""

import contextlib
import os
import weakref

import torch

_SCOPES = os.environ.get("ERGO_PROFILE_SCOPES", "0") == "1"
# Fused Triton kernels (triton_ops.py) instead of the eager torch ops below.
# On by default; ERGO_TRITON=0 selects the torch reference path.
USE_TRITON = os.environ.get("ERGO_TRITON", "1") == "1"
# ERGO_ZERO_MOE_BUFFERS=1: the MoE grouped GEMMs write into torch.zeros buffers (moe.py), so a row a kernel leaves
# unwritten reads as 0, not stale memory. An A/B switch for the NaN hunt (job 9159870); off by default.
ZERO_MOE_BUFFERS = os.environ.get("ERGO_ZERO_MOE_BUFFERS", "0") == "1"


def scope(name: str):
    """Named profiler range (only when ERGO_PROFILE_SCOPES=1, to avoid overhead)."""
    return torch.profiler.record_function(f"ergo::{name}") if _SCOPES else contextlib.nullcontext()


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """fp32 out: x / sqrt(mean(x^2) + eps) * weight."""
    x = x.float()
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if weight is None else y * weight.float()


def relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x).square()


# One cos/sin table per (head_dim, theta, max_pos, device), shared by every local layer: each table
# is max_pos x head_dim/2 x 2 fp32, so per-layer copies cost ~1 GiB per tile at 128K positions and ~8 GiB
# at Ergo's full 1M, which vLLM then takes out of the KV cache. The cache holds the tables weakly: the
# InterleavedRope instances own them, so they go with the last layer that uses them (a model reload with
# another max_model_len does not keep the old ones).
class _RopeTables:
    __slots__ = ("cos", "sin", "__weakref__")

    def __init__(self, cos: torch.Tensor, sin: torch.Tensor) -> None:
        self.cos, self.sin = cos, sin


_ROPE_TABLES: "weakref.WeakValueDictionary[tuple, _RopeTables]" = weakref.WeakValueDictionary()


def _resolved(device) -> torch.device:
    """`device` with its index: an accelerator without one (torch.device("xpu")) means the current one."""
    d = torch.device(device)
    if d.type != "cpu" and d.index is None:
        backend = getattr(torch, d.type, None)
        if backend is not None and hasattr(backend, "current_device"):
            d = torch.device(d.type, backend.current_device())
    return d


class InterleavedRope:
    """GPT-J style (interleaved, non-neox) RoPE in fp32, built lazily on device, shared across layers."""

    def __init__(self, head_dim: int, theta: float, max_pos: int) -> None:
        self.head_dim, self.theta, self.max_pos = head_dim, theta, max_pos
        self.cos = self.sin = None
        self._tables = None   # keeps the shared tables alive while this layer exists

    def _build(self, device: torch.device):
        key = (self.head_dim, float(self.theta), self.max_pos, device)
        tables = _ROPE_TABLES.get(key)
        if tables is None:
            inv = 1.0 / (self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float64,
                                                      device=device) / self.head_dim))
            t = torch.arange(self.max_pos, dtype=torch.float64, device=device)
            f = torch.outer(t, inv)
            tables = _RopeTables(f.cos().float(), f.sin().float())
            del f
            _ROPE_TABLES[key] = tables
        self._tables = tables
        self.cos, self.sin = tables.cos, tables.sin

    def tables(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        """cos/sin [max_pos, head_dim/2] fp32 on `device`."""
        device = _resolved(device)
        if self.cos is None or self.cos.device != device:
            self._build(device)
        return self.cos, self.sin

    def __call__(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """x: [T, heads, head_dim] fp32."""
        self.tables(x.device)
        cos = self.cos[positions].unsqueeze(1)
        sin = self.sin[positions].unsqueeze(1)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).flatten(-2)


def residual_coefficients(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """sigmoid(s) * branch + sqrt(1 - sigmoid(s)^2) * residual (stable form)."""
    scale = scale.float()
    s = torch.sigmoid(scale)
    r = torch.where(
        scale < 1.0,
        torch.sqrt(1.0 - s * s),
        s * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
    )
    return s, r


def residual_norm_torch(branch, residual, post_w, branch_coef, residual_coef, next_w, eps,
                  out_dtype, shared=None, shared_scale=None):
    """One Ergo sublayer boundary (see vLLM PR #71117 ops/norm.py).

    branch = rms(bf16(branch + bf16(rms(shared) * shared_scale)))*post_w
    residual = bc * branch + rc * residual  (fp32)
    returns (residual, bf16(rms(residual) * next_w))
    """
    b = branch.float()
    if shared is not None:
        sh = rms_norm(shared, shared_scale, eps).to(torch.bfloat16).float()
        b = (b + sh).to(torch.bfloat16).float()
    b = rms_norm(b, post_w, eps)
    residual = branch_coef * b + residual_coef * residual
    if next_w is None:  # last layer of a non-final PP stage
        return residual, None
    return residual, rms_norm(residual, next_w, eps).to(out_dtype)


if USE_TRITON:
    from .triton_ops import residual_norm  # noqa: E402,F401
else:
    residual_norm = residual_norm_torch
