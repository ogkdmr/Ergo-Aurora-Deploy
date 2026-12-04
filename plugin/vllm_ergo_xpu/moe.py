"""Ergo MoE on Intel XPU.

Ergo RMS-normalizes every routed expert output with a per-expert scale *before*
the weighted top-k sum. The stock XPU fused-MoE kernel fuses that sum
(`moe_gather`), so we reuse its remap + grouped GEMMs and insert the norm on the
permuted GEMM2 output just before the gather.

Expert parallelism is done by hand inside the TP group: rank r owns experts
[r*E/tp, (r+1)*E/tp); every rank routes all tokens, computes its local routes,
and the partial sums are all-reduced.
"""

from functools import partial

import torch
from torch import nn

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear

from . import nan_check, ops
from .ops import relu2, rms_norm, scope


def _rerun_gemm(alloc, like, **gemm):
    """nan_check replay: the same grouped-GEMM call into a fresh buffer shaped like `like`."""
    out = alloc(like.shape, dtype=like.dtype, device=like.device)
    torch.ops._xpu_C.cutlass_grouped_gemm_interface(ptr_D=out, **gemm)
    return out


def _rerun_act(act_func, gemm1_out):
    out = torch.empty_like(gemm1_out)
    act_func(out, gemm1_out)
    return out


class ErgoXpuFusedMoe:
    """Thin wrapper over vllm_xpu_kernels' MXFP4 grouped-GEMM MoE path with a
    per-expert output RMSNorm inserted before the top-k gather."""

    def __init__(self, w13, w13_scales, w2, w2_scales, top_k, expert_map,
                 norm_scale, eps, layer_id=None):
        from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe

        self.impl = XpuFusedMoe(
            w13=w13.view(torch.float4_e2m1fn_x2),
            w13_scales=w13_scales,
            w13_bias=None,
            w2=w2.view(torch.float4_e2m1fn_x2),
            w2_scales=w2_scales,
            w2_bias=None,
            n_experts_per_token=top_k,
            activation="relu2_no_mul",
            num_experts=w13.shape[0],
            expert_map=expert_map,
        )
        assert self.impl.is_mxfp4 and not self.impl._use_ref
        self.norm_scale = norm_scale  # [E_local, H] fp32
        self.eps = eps
        self.layer_id = layer_id  # names the layer in nan_check's reports

    def __call__(self, hidden_states, topk_weights, topk_ids):
        m = self.impl
        num_rows, hidden_size = hidden_states.shape
        n_in = m.n_experts_per_token * num_rows
        dev = hidden_states.device
        remapped = torch.empty((n_in, hidden_size), dtype=hidden_states.dtype, device=dev)
        rows_per_expert = torch.zeros((m.num_experts,), dtype=torch.int32, device=dev)
        unperm_to_perm = torch.empty((num_rows, m.n_experts_per_token),
                                     dtype=torch.int32, device=dev)
        torch.ops._moe_C.remap_hidden_states(
            hidden_states=hidden_states,
            hidden_states_scales=None,
            remapped_hidden_states=remapped,
            remapped_hidden_states_scales=None,
            expert_map=m.expert_map,
            rows_per_expert=rows_per_expert,
            unpermuted_row_to_permuted_row=unperm_to_perm,
            topk_ids=topk_ids,
            total_experts_num=m.total_experts_num,
            local_experts_num=m.local_experts_num,
        )
        if nan_check.ENABLED:  # remap writes rows [0, total) only; invalid bookkeeping raises (see nan_check)
            routes = self._routes = nan_check.Routes(topk_ids, topk_weights, m.expert_map,
                                                     rows_per_expert, unperm_to_perm)
            total = nan_check.check_remap(self.layer_id, routes, hidden_states, remapped)
        inter = m.inter_size * m.inter_size_scale
        gemm1_out = (torch.zeros if ops.ZERO_MOE_BUFFERS else torch.empty)((n_in, inter), dtype=hidden_states.dtype,
                                                                            device=dev)
        torch.ops._xpu_C.cutlass_grouped_gemm_interface(
            ptr_A=remapped, ptr_A_scale=None, ptr_B=m.w13,
            ptr_B_scale=m.gemm1_wei_scales, ptr_bias=None, ptr_D=gemm1_out,
            rows_per_expert=rows_per_expert, N=inter, K=hidden_size,
            num_experts=m.num_experts)
        if nan_check.ENABLED:
            nan_check.check(self.layer_id, "moe.gemm1", {"gemm1_out": gemm1_out[:total]},
                            inputs={"remapped": remapped[:total]}, routes=routes, rows="permuted",
                            replay=partial(_rerun_gemm, torch.empty, gemm1_out, ptr_A=remapped,
                                           ptr_A_scale=None, ptr_B=m.w13, ptr_B_scale=m.gemm1_wei_scales,
                                           ptr_bias=None, rows_per_expert=rows_per_expert, N=inter,
                                           K=hidden_size, num_experts=m.num_experts))
        act = torch.empty_like(gemm1_out)
        m.act_func(act, gemm1_out)
        if nan_check.ENABLED:
            nan_check.check(self.layer_id, "moe.act", {"act": act[:total]},
                            inputs={"gemm1_out": gemm1_out[:total]}, routes=routes, rows="permuted",
                            replay=partial(_rerun_act, m.act_func, gemm1_out))
        del gemm1_out
        # Rows of non-local routes are never written by the GEMM: the torch
        # path needs them zeroed, the Triton gather skips them via expert_map.
        alloc = torch.empty if ops.USE_TRITON and not ops.ZERO_MOE_BUFFERS else torch.zeros
        gemm2_out = alloc((n_in, hidden_size), dtype=hidden_states.dtype, device=dev)
        torch.ops._xpu_C.cutlass_grouped_gemm_interface(
            ptr_A=act, ptr_A_scale=None, ptr_B=m.w2,
            ptr_B_scale=m.gemm2_wei_scales, ptr_bias=None, ptr_D=gemm2_out,
            rows_per_expert=rows_per_expert, N=hidden_size, K=inter,
            num_experts=m.num_experts)
        if nan_check.ENABLED:
            nan_check.check(self.layer_id, "moe.gemm2", {"gemm2_out": gemm2_out[:total]},
                            inputs={"act": act[:total]}, routes=routes, rows="permuted",
                            replay=partial(_rerun_gemm, alloc, gemm2_out, ptr_A=act, ptr_A_scale=None,
                                           ptr_B=m.w2, ptr_B_scale=m.gemm2_wei_scales, ptr_bias=None,
                                           rows_per_expert=rows_per_expert, N=hidden_size, K=inter,
                                           num_experts=m.num_experts))
        del act
        with scope("moe_expert_norm_gather"):
            if ops.USE_TRITON:
                from .triton_ops import expert_norm_gather

                out = expert_norm_gather(gemm2_out, self.norm_scale, topk_weights,
                                         topk_ids, m.expert_map, unperm_to_perm,
                                         self.eps, hidden_states.dtype)
            else:
                out = self._norm_gather(gemm2_out, rows_per_expert, topk_weights,
                                        unperm_to_perm, hidden_states)
        if nan_check.ENABLED:
            again = (partial(expert_norm_gather, gemm2_out, self.norm_scale, topk_weights, topk_ids,
                             m.expert_map, unperm_to_perm, self.eps, hidden_states.dtype)
                     if ops.USE_TRITON else
                     partial(self._norm_gather, gemm2_out, rows_per_expert, topk_weights,
                             unperm_to_perm, hidden_states))
            nan_check.check(self.layer_id, "moe.expert_norm_gather", {"routed": out},
                            inputs={"gemm2_out": gemm2_out[:total], "topk_weights": topk_weights},
                            routes=routes, replay=again)
        return out

    def _norm_gather(self, gemm2_out, rows_per_expert, topk_weights, unperm_to_perm,
                     hidden_states):
        m, dev, n_in = self.impl, gemm2_out.device, gemm2_out.shape[0]
        # Permuted rows are grouped by local expert in order: recover each
        # row's local expert id without a host sync.
        ends = torch.cumsum(rows_per_expert, 0)
        row_ids = torch.arange(n_in, device=dev, dtype=ends.dtype)
        eid = torch.searchsorted(ends, row_ids, right=True).clamp_(max=m.num_experts - 1)
        # Ergo: y = bf16(rmsnorm(x) * scale[expert]); zero rows stay zero.
        normed = rms_norm(gemm2_out, self.norm_scale[eid], self.eps).to(hidden_states.dtype)
        if nan_check.ENABLED:
            total = self._routes.total
            nan_check.check(self.layer_id, "moe.expert_norm", {"normed": normed[:total]},
                            inputs={"gemm2_out": gemm2_out[:total]}, routes=self._routes,
                            rows="permuted")
        output = torch.zeros_like(hidden_states)
        torch.ops._moe_C.moe_gather(output, normed, topk_weights,
                                    unperm_to_perm, m.num_experts)
        return output


class ErgoMoE(nn.Module):
    """Sigmoid-routed ReLU^2 MXFP4 experts (EP over the TP group) + a
    TP-sharded shared expert. Returns (routed_sum, shared_pre_norm)."""

    def __init__(self, config, prefix: str = "", layer_id: int | None = None) -> None:
        super().__init__()
        self.layer_id = layer_id  # names the layer in nan_check's reports
        H = config.hidden_size
        I = config.moe_intermediate_size
        E = config.num_experts
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        assert E % self.tp_size == 0
        self.n_local = E // self.tp_size
        self.first_expert = self.tp_rank * self.n_local
        self.num_experts = E
        self.top_k = config.num_experts_per_tok
        self.scaling = config.moe_routed_scaling_factor or 1.0
        self.eps = config.rms_norm_eps
        nl = self.n_local
        p = lambda *s, dt: nn.Parameter(torch.empty(*s, dtype=dt), requires_grad=False)
        self.gate_weight = p(E, H, dt=torch.bfloat16)
        self.router_bias = p(E, dt=torch.float32)
        # Checkpoint layout [E, out, in/2] uint8 (fp4x2) + [E, out, in/32] E8M0.
        self.w13 = p(nl, I, H // 2, dt=torch.uint8)
        self.w13_scale = p(nl, I, H // 32, dt=torch.uint8)
        self.w2 = p(nl, H, I // 2, dt=torch.uint8)
        self.w2_scale = p(nl, H, I // 32, dt=torch.uint8)
        self.expert_output_norm_scale = p(nl, H, dt=torch.float32)
        self.shared_up_proj = ColumnParallelLinear(
            H, config.shared_intermediate_size, bias=False,
            prefix=f"{prefix}.shared_up_proj")
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size, H, bias=False,
            prefix=f"{prefix}.shared_down_proj")
        self.shared_expert_output_norm_scale = p(H, dt=torch.float32)
        self._kernel = None

    # ---- weight loading -------------------------------------------------
    def load_ckpt_weight(self, name: str, w: torch.Tensor, pre_sliced: bool = False) -> str:
        """`name` is relative to `feed_forward.` in the checkpoint; returns the
        name of the parameter it filled."""
        lo, hi = self.first_expert, self.first_expert + self.n_local
        direct = {
            "router_bias": self.router_bias,
            "shared_expert_output_norm.scale": self.shared_expert_output_norm_scale,
        }
        experts = {
            "up_proj": self.w13, "up_proj_scale": self.w13_scale,
            "down_proj": self.w2, "down_proj_scale": self.w2_scale,
            "expert_output_norm.scale": self.expert_output_norm_scale,
        }
        if name == "gate_kernel":  # stored [in, out]
            self.gate_weight.data.copy_(w.t())
            return "gate_weight"
        if name in direct:
            param = direct[name]
            param.data.copy_(w)
        elif name in experts:
            param = experts[name]
            param.data.copy_(w if pre_sliced else w[lo:hi])
        elif name in ("shared_up_proj", "shared_down_proj"):  # stored [in, out]
            lin = getattr(self, name)
            lin.weight.weight_loader(lin.weight, w.t())
            return f"{name}.weight"
        else:
            raise KeyError(name)
        return next(n for n, p in self.named_parameters(recurse=False) if p is param)

    def _get_kernel(self) -> ErgoXpuFusedMoe:
        if self._kernel is None:
            dev = self.w13.device
            expert_map = torch.full((self.num_experts,), -1, dtype=torch.int32, device=dev)
            expert_map[self.first_expert:self.first_expert + self.n_local] = torch.arange(
                self.n_local, dtype=torch.int32, device=dev)
            self._kernel = ErgoXpuFusedMoe(
                self.w13.data, self.w13_scale.data, self.w2.data, self.w2_scale.data,
                self.top_k, expert_map, self.expert_output_norm_scale.data, self.eps,
                layer_id=self.layer_id)
        return self._kernel

    # ---- forward ----------------------------------------------------------
    def route(self, x: torch.Tensor):
        """DeepSeek-V3 style sigmoid routing with selection bias, renormalized
        top-k, then the routed scaling factor."""
        if ops.USE_TRITON:
            from .triton_ops import route

            if getattr(self, "_gate_f32", None) is None:
                self._gate_f32 = self.gate_weight.float()
            logits = torch.matmul(x.float(), self._gate_f32.t())
            if nan_check.ENABLED:
                nan_check.check(self.layer_id, "moe.router_logits", {"logits": logits}, inputs={"x": x},
                                replay=partial(torch.matmul, x.float(), self._gate_f32.t()))
            w, ids = route(logits, self.router_bias, self.top_k, self.scaling)
            if nan_check.ENABLED:
                nan_check.check_routes(self.layer_id, logits, w, ids, self.num_experts,
                                       replay=partial(route, logits, self.router_bias, self.top_k, self.scaling))
            return w, ids
        logits = torch.matmul(x.float(), self.gate_weight.float().t())
        if nan_check.ENABLED:
            nan_check.check(self.layer_id, "moe.router_logits", {"logits": logits}, inputs={"x": x},
                            replay=partial(torch.matmul, x.float(), self.gate_weight.float().t()))
        scores = torch.sigmoid(logits)
        _, ids = torch.topk(scores + self.router_bias, self.top_k, dim=-1, sorted=False)
        w = scores.gather(1, ids)
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-20) * self.scaling
        w, ids = w.float().contiguous(), ids.to(torch.int32).contiguous()
        if nan_check.ENABLED:
            nan_check.check_routes(self.layer_id, logits, w, ids, self.num_experts)
        return w, ids

    def forward(self, x: torch.Tensor):
        with scope("moe_shared_expert_allreduce"):
            up, _ = self.shared_up_proj(x)
            shared, _ = self.shared_down_proj(relu2(up))
        if nan_check.ENABLED:
            nan_check.check(self.layer_id, "moe.shared_up", {"up": up}, inputs={"x": x},
                            replay=partial(self.shared_up_proj, x))
            nan_check.check(self.layer_id, "moe.shared_down", {"shared": shared}, inputs={"up": up},
                            note="its GEMM is followed by a TP all-reduce: see the other ranks' reports")
        with scope("moe_route"):
            topk_w, topk_ids = self.route(x)
        with scope("moe_experts"):
            routed = self._get_kernel()(x.contiguous(), topk_w, topk_ids)
        if self.tp_size > 1:
            if nan_check.ENABLED:
                local = routed  # the XPU all-reduce is out of place: this rank's partial sum
            with scope("moe_allreduce"):
                routed = tensor_model_parallel_all_reduce(routed)
            if nan_check.ENABLED:
                nan_check.check(self.layer_id, "moe.routed_allreduce", {"routed": routed},
                                inputs={"local_routed": local},
                                note="this rank's partial sum is finite: another rank's, or the all-reduce")
        return routed, shared
