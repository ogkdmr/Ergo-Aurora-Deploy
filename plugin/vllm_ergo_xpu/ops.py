"""Plain-torch versions of Ergo's fused CUDA/Triton ops (fp32 math)."""

import contextlib
import os

import torch

_SCOPES = os.environ.get("ERGO_PROFILE_SCOPES", "0") == "1"
# Fused Triton kernels (triton_ops.py) instead of the eager torch ops below.
# On by default; ERGO_TRITON=0 selects the torch reference path.
USE_TRITON = os.environ.get("ERGO_TRITON", "1") == "1"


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
# at Ergo's full 1M, which vLLM then takes out of the KV cache.
_ROPE_TABLES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


class InterleavedRope:
    """GPT-J style (interleaved, non-neox) RoPE in fp32, built lazily on device, shared across layers."""

    def __init__(self, head_dim: int, theta: float, max_pos: int) -> None:
        self.head_dim, self.theta, self.max_pos = head_dim, theta, max_pos
        self.cos = self.sin = None

    def _build(self, device):
        key = (self.head_dim, float(self.theta), self.max_pos, torch.device(device))
        if key not in _ROPE_TABLES:
            inv = 1.0 / (self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float64,
                                                      device=device) / self.head_dim))
            t = torch.arange(self.max_pos, dtype=torch.float64, device=device)
            f = torch.outer(t, inv)
            _ROPE_TABLES[key] = (f.cos().float(), f.sin().float())
            del f
        self.cos, self.sin = _ROPE_TABLES[key]

    def tables(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        """cos/sin [max_pos, head_dim/2] fp32 on `device`."""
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
