"""Fused Triton kernels for Ergo on Intel XPU (issue #1).

Each kernel replaces a chain of small eager PyTorch ops from `ops.py` /
`moe.py` with one launch; at decode batch sizes those chains are dominated by
launch overhead. Semantics match the torch versions (FP32 math, same BF16
rounding points); see tests/test_triton_ops.py.

On by default; ERGO_TRITON=0 falls back to the torch ops (see `ops.USE_TRITON`).
"""

import torch
import triton
import triton.language as tl


# --------------------------------------------------------------------------
# 1. Sublayer boundary: [shared-expert norm + add] + post-norm + gated
#    residual + next projection's input norm. Port of vLLM PR #71117
#    vllm/models/ergo/nvidia/ops/norm.py.
# --------------------------------------------------------------------------
@triton.jit
def _residual_norm_kernel(branch_ptr, shared_ptr, shared_scale_ptr, post_w_ptr,
                          bc_ptr, rc_ptr, residual_ptr, next_w_ptr,
                          residual_out_ptr, next_out_ptr, H, eps,
                          HAS_SHARED: tl.constexpr, HAS_NEXT: tl.constexpr,
                          BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    offs = row * H + cols
    b = tl.load(branch_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SHARED:
        sh = tl.load(shared_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        ss = tl.load(shared_scale_ptr + cols, mask=mask, other=0.0)
        rstd_sh = tl.rsqrt(tl.sum(sh * sh, axis=0) / H + eps)
        sh = (sh * rstd_sh * ss).to(tl.bfloat16).to(tl.float32)
        b = (b + sh).to(tl.bfloat16).to(tl.float32)
    pw = tl.load(post_w_ptr + cols, mask=mask, other=0.0)
    b = b * tl.rsqrt(tl.sum(b * b, axis=0) / H + eps) * pw
    res = tl.load(residual_ptr + offs, mask=mask, other=0.0)
    bc = tl.load(bc_ptr + cols, mask=mask, other=0.0)
    rc = tl.load(rc_ptr + cols, mask=mask, other=0.0)
    res = bc * b + rc * res
    tl.store(residual_out_ptr + offs, res, mask=mask)
    if HAS_NEXT:
        nw = tl.load(next_w_ptr + cols, mask=mask, other=0.0)
        y = res * tl.rsqrt(tl.sum(res * res, axis=0) / H + eps) * nw
        tl.store(next_out_ptr + offs, y.to(next_out_ptr.dtype.element_ty), mask=mask)


def residual_norm(branch, residual, post_w, branch_coef, residual_coef, next_w, eps,
                  out_dtype, shared=None, shared_scale=None):
    branch, residual = branch.contiguous(), residual.contiguous()
    T, H = residual.shape
    residual_out = torch.empty_like(residual)
    next_out = torch.empty((T, H), dtype=out_dtype, device=residual.device) \
        if next_w is not None else None
    if T:
        _residual_norm_kernel[(T,)](
            branch, shared.contiguous() if shared is not None else branch,
            shared_scale if shared is not None else post_w,
            post_w, branch_coef, residual_coef, residual,
            next_w if next_w is not None else post_w,
            residual_out, next_out if next_out is not None else residual_out,
            H, eps, HAS_SHARED=shared is not None, HAS_NEXT=next_w is not None,
            BLOCK=triton.next_power_of_2(H), num_warps=16)
    return residual_out, next_out


# --------------------------------------------------------------------------
# 2. Per-head QK RMSNorm + interleaved (GPT-J) RoPE, reading the fused qkv
#    projection output and writing contiguous q / k.
# --------------------------------------------------------------------------
@triton.jit
def _qk_norm_rope_kernel(qkv_ptr, q_out_ptr, k_out_ptr, qw_ptr, kw_ptr, pos_ptr,
                         cos_ptr, sin_ptr, qkv_stride, NH, NKV, eps,
                         HAS_ROPE: tl.constexpr, D: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    half = tl.arange(0, D // 2)
    row = qkv_ptr + t * qkv_stride
    if h < NH:
        src = row + h * D
        w1 = tl.load(qw_ptr + 2 * half)
        w2 = tl.load(qw_ptr + 2 * half + 1)
        dst = q_out_ptr + (t * NH + h) * D
    else:
        src = row + (NH + (h - NH)) * D
        w1 = tl.load(kw_ptr + 2 * half)
        w2 = tl.load(kw_ptr + 2 * half + 1)
        dst = k_out_ptr + (t * NKV + (h - NH)) * D
    x1 = tl.load(src + 2 * half).to(tl.float32)  # even lanes
    x2 = tl.load(src + 2 * half + 1).to(tl.float32)  # odd lanes
    rstd = tl.rsqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D + eps)
    x1 = x1 * rstd * w1
    x2 = x2 * rstd * w2
    if HAS_ROPE:
        p = tl.load(pos_ptr + t).to(tl.int64)
        c = tl.load(cos_ptr + p * (D // 2) + half)
        s = tl.load(sin_ptr + p * (D // 2) + half)
        x1, x2 = x1 * c - x2 * s, x2 * c + x1 * s
    tl.store(dst + 2 * half, x1.to(dst.dtype.element_ty))
    tl.store(dst + 2 * half + 1, x2.to(dst.dtype.element_ty))

def qk_norm_rope(qkv, nh, nkv, head_dim, q_w, k_w, eps, positions, cos, sin):
    """qkv: [T, (nh+2nkv)*D] (last dim contiguous). cos/sin: [max_pos, D/2] fp32
    or None for NoPE layers. Returns contiguous q [T, nh*D], k [T, nkv*D]."""
    T = qkv.shape[0]
    q = torch.empty((T, nh * head_dim), dtype=qkv.dtype, device=qkv.device)
    k = torch.empty((T, nkv * head_dim), dtype=qkv.dtype, device=qkv.device)
    if T:
        has_rope = cos is not None
        _qk_norm_rope_kernel[(T, nh + nkv)](
            qkv, q, k, q_w, k_w, positions if has_rope else q_w,
            cos if has_rope else q_w, sin if has_rope else q_w,
            qkv.stride(0), nh, nkv, eps, HAS_ROPE=has_rope, D=head_dim, num_warps=1)
    return q, k


# --------------------------------------------------------------------------
# 3. Per-expert output RMSNorm + top-k weighted gather (replaces searchsorted
#    + scale gather + norm + moe_gather). Port of the "loop" kernel in vLLM PR
#    #71117 post_expert_norm.py with PERMUTED + EXPERT_MAP + PER_EXPERT_WEIGHT
#    + ROUND_ROUTES.
# --------------------------------------------------------------------------
@triton.jit
def _expert_norm_gather_kernel(x_ptr, w_ptr, tw_ptr, ids_ptr, emap_ptr, perm_ptr,
                               out_ptr, K, H, eps, BLOCK_H: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for j in range(K):
        e = tl.load(ids_ptr + t * K + j)
        slot = tl.load(emap_ptr + e)
        row = tl.load(perm_ptr + t * K + j)
        local = (slot >= 0) & (row >= 0)
        if local:
            x = tl.load(x_ptr + row.to(tl.int64) * H + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + slot.to(tl.int64) * H + offs, mask=mask, other=0.0)
            y = x * tl.rsqrt(tl.sum(x * x, axis=0) / H + eps) * w
            y = y.to(tl.bfloat16).to(tl.float32)
            acc += y * tl.load(tw_ptr + t * K + j)
    tl.store(out_ptr + t * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def expert_norm_gather(gemm2_out, norm_scale, topk_weights, topk_ids, expert_map,
                       unperm_to_perm, eps, out_dtype):
    T, K = topk_ids.shape
    H = gemm2_out.shape[1]
    out = torch.empty((T, H), dtype=out_dtype, device=gemm2_out.device)
    if T:
        _expert_norm_gather_kernel[(T,)](
            gemm2_out, norm_scale, topk_weights.contiguous(), topk_ids.contiguous(),
            expert_map, unperm_to_perm.contiguous(), out, K, H, eps,
            BLOCK_H=triton.next_power_of_2(H), num_warps=16)
    return out


# --------------------------------------------------------------------------
# 4. Router: sigmoid + selection bias + top-k + renormalize + routed scale,
#    on FP32 logits.
# --------------------------------------------------------------------------
@triton.jit
def _route_kernel(logits_ptr, bias_ptr, w_out_ptr, ids_out_ptr, E, scaling,
                  K: tl.constexpr, BLOCK_E: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    logit = tl.load(logits_ptr + t * E + offs, mask=mask, other=0.0)
    score = tl.sigmoid(logit)
    sel = tl.where(mask, score + tl.load(bias_ptr + offs, mask=mask, other=0.0), -float("inf"))
    kk = tl.arange(0, K)
    ws = tl.zeros([K], dtype=tl.float32)
    ids = tl.zeros([K], dtype=tl.int32)
    for j in tl.static_range(K):
        idx = tl.argmax(sel, axis=0)
        w = tl.sum(tl.where(offs == idx, score, 0.0), axis=0)
        ws = tl.where(kk == j, w, ws)
        ids = tl.where(kk == j, idx.to(tl.int32), ids)
        sel = tl.where(offs == idx, -float("inf"), sel)
    total = tl.maximum(tl.sum(ws, axis=0), 1e-20)
    tl.store(w_out_ptr + t * K + kk, ws / total * scaling)
    tl.store(ids_out_ptr + t * K + kk, ids)

def route(logits, bias, top_k, scaling):
    T, E = logits.shape
    w = torch.empty((T, top_k), dtype=torch.float32, device=logits.device)
    ids = torch.empty((T, top_k), dtype=torch.int32, device=logits.device)
    if T:
        _route_kernel[(T,)](logits.contiguous(), bias, w, ids, E, scaling, K=top_k,
                            BLOCK_E=triton.next_power_of_2(E), num_warps=4)
    return w, ids
