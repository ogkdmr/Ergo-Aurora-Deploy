"""A pure-torch replay of the plugin's Ergo forward (plugin/vllm_ergo_xpu/model.py and moe.py), for checks against an
independent reference. It needs neither vLLM nor an XPU.

Every function names the plugin code it replays, in the same order of operations. The arithmetic is ops.py's own
(rms_norm, relu2, InterleavedRope, residual_coefficients, residual_norm_torch) wherever the plugin uses ops.py; the
plugin's eager torch path (ERGO_TRITON=0) is the one replayed, which tests/test_triton_ops.py ties to the Triton kernels.
vLLM's layers are replaced by their math at TP=1, PP=1:
- QKVParallelLinear, ColumnParallelLinear, RowParallelLinear and ParallelLMHead are `x @ W.T`, accumulated in FP32 and
  rounded to the activation dtype, as the XPU GEMMs do.
- `Attention` is softmax(q k^T * scale) v with a causal mask and, on local layers, vLLM's sliding window: the
  flash-attention backend turns `per_layer_sliding_window=W` into `window_size=(W - 1, 0)`, so a query attends to itself
  and the W - 1 tokens before it.
- The XPU MXFP4 grouped GEMMs are matmuls with the dequantized experts (`deq_mxfp4`), BF16-exact.

Weights are read from a checkpoint in the published MXFP4 layout with the plugin's loader rules
(ErgoForCausalLM._iter_local_weights / load_weights, ErgoMoE.load_ckpt_weight).
"""

import contextlib
import json
import os

import torch
import torch.nn.functional as F

from vllm_ergo_xpu import ops
from vllm_ergo_xpu.config import ErgoConfig
from vllm_ergo_xpu.ops import InterleavedRope, relu2, residual_coefficients, rms_norm

# tests/test_moe.py: the MXFP4 reference that the XPU kernel is tested against.
FP4 = [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6]


def deq_mxfp4(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """[..., out, in/2] u8 FP4 (low nibble first) + [..., out, in/32] E8M0 -> fp32. A copy of tests/test_moe.py `deq`,
    which imports vLLM; test_mxfp4_dequant.py checks that the two agree bit for bit on the real checkpoint."""
    lut = torch.tensor(FP4, device=q.device)
    v = torch.stack([lut[(q & 0xF).long()], lut[(q >> 4).long()]], -1).flatten(-2)
    return v * torch.exp2(s.float() - 127).repeat_interleave(32, -1)


# model.py: ErgoForCausalLM._LAYER_MAP
LAYER_MAP = {
    "attention_norm.weight": "attention_norm_weight",
    "post_attention_norm.weight": "post_attention_norm_weight",
    "post_attention_residual.scale": "post_attention_residual_scale",
    "ffn_norm.weight": "ffn_norm_weight",
    "post_ffn_norm.weight": "post_ffn_norm_weight",
    "post_ffn_residual.scale": "post_ffn_residual_scale",
    "attention.q_norm.weight": "attention.q_norm_weight",
    "attention.k_norm.weight": "attention.k_norm_weight",
}
# model.py: _iter_local_weights
EXPERT_KEYS = ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale", "expert_output_norm.scale")


def load_config(model_dir: str) -> ErgoConfig:
    with open(os.path.join(model_dir, "config.json")) as f:
        return ErgoConfig(**json.load(f))


def iter_checkpoint(model_dir: str, names=None):
    """model.py ErgoForCausalLM._iter_local_weights at TP=1, PP=1: every tensor (or those in `names`), the experts via
    get_slice."""
    from safetensors import safe_open

    with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
        wmap = json.load(f)["weight_map"]
    by_file: dict[str, list[str]] = {}
    for name, fname in wmap.items():
        if names is None or name in names:
            by_file.setdefault(fname, []).append(name)
    for fname in sorted(by_file):
        with safe_open(os.path.join(model_dir, fname), framework="pt") as fh:
            for name in by_file[fname]:
                sub = name.split(".feed_forward.", 1)[-1]
                if ".feed_forward." in name and sub in EXPERT_KEYS:
                    n = fh.get_slice(name).get_shape()[0]
                    yield name, fh.get_slice(name)[0:n], True
                else:
                    yield name, fh.get_tensor(name), False


def load_params(model_dir: str, config: ErgoConfig, dtype: torch.dtype, names=None) -> dict[str, torch.Tensor]:
    """The plugin's parameters after load_weights, by their names in ErgoForCausalLM.named_parameters(), in the dtypes
    the plugin allocates (model.py `_p` is FP32; linear layers take the model dtype; moe.py fixes the rest)."""
    params: dict[str, torch.Tensor] = {}
    for name, w, _pre_sliced in iter_checkpoint(model_dir, names):  # model.py: load_weights
        if name == "tok_embeddings.weight":
            params["model.embed_tokens.weight"] = w.float()  # VocabParallelEmbedding(params_dtype=float32)
            continue
        if name in ("norm.weight", "output.weight"):
            if name == "norm.weight":
                params["model.norm_weight"] = w.float()
            else:
                params["lm_head.weight"] = w.to(dtype)  # ParallelLMHead: model dtype
            continue
        _, idx, rest = name.split(".", 2)
        idx = int(idx)
        pre = f"model.layers.{idx}."
        if rest in LAYER_MAP:
            params[pre + LAYER_MAP[rest]] = w.float()
        elif rest.startswith("feed_forward.") and config.is_moe_layer(idx):
            attr, value = _moe_ckpt_weight(rest[len("feed_forward."):], w, dtype)
            params[pre + "feed_forward." + attr] = value
        else:  # attention.wqkv/wo, dense feed_forward.up/down
            params[pre + rest] = w.to(dtype)
    return params


def _moe_ckpt_weight(name: str, w: torch.Tensor, dtype: torch.dtype) -> tuple[str, torch.Tensor]:
    """moe.py: ErgoMoE.load_ckpt_weight at TP=1 (all experts local), with the parameter dtypes of ErgoMoE.__init__."""
    if name == "gate_kernel":  # stored [in, out]
        return "gate_weight", w.t().to(torch.bfloat16)
    direct = {"router_bias": "router_bias", "shared_expert_output_norm.scale": "shared_expert_output_norm_scale"}
    if name in direct:
        return direct[name], w.float()
    experts = {"up_proj": "w13", "up_proj_scale": "w13_scale", "down_proj": "w2", "down_proj_scale": "w2_scale"}
    if name in experts:
        return experts[name], w.to(torch.uint8)
    if name == "expert_output_norm.scale":
        return "expert_output_norm_scale", w.float()
    if name in ("shared_up_proj", "shared_down_proj"):  # stored [in, out]
        return f"{name}.weight", w.t().to(dtype)
    raise KeyError(name)


def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """vLLM's unquantized linear layers at TP=1 (and the MXFP4 GEMMs on dequantized weights): x @ W.T, FP32
    accumulation, output in the activation dtype."""
    return (x.float() @ w.float().t()).to(x.dtype)


def vllm_attention(q, k, v, num_heads, num_kv_heads, head_dim, scale, sliding_window):
    """vLLM Attention (flash-attention backend) on one sequence: causal, GQA with query head h on KV head
    h // (num_heads / num_kv_heads), and on local layers window_size=(sliding_window - 1, 0)."""
    T = q.shape[0]
    rep = num_heads // num_kv_heads
    qh = q.view(T, num_heads, head_dim).transpose(0, 1).float()
    kh = k.view(T, num_kv_heads, head_dim).transpose(0, 1).float().repeat_interleave(rep, 0)
    vh = v.view(T, num_kv_heads, head_dim).transpose(0, 1).float().repeat_interleave(rep, 0)
    pos = torch.arange(T, device=q.device)
    dist = pos[:, None] - pos[None, :]  # query - key
    mask = dist >= 0
    if sliding_window is not None:
        mask = mask & (dist <= sliding_window - 1)
    o = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, scale=scale)
    return o.transpose(0, 1).reshape(T, num_heads * head_dim).to(q.dtype)


@contextlib.contextmanager
def shared_add_rounding(dtype: torch.dtype):
    """ops.residual_norm_torch (like the Triton kernel and upstream's) rounds the shared-expert sum to BF16 whatever the
    model dtype, which is right for BF16 serving. For an FP32 comparison, pin that rounding to `dtype`."""
    if dtype == torch.bfloat16:
        yield
        return

    class _Torch:
        def __getattr__(self, name):
            return dtype if name == "bfloat16" else getattr(torch, name)

    saved, ops.torch = ops.torch, _Torch()
    try:
        yield
    finally:
        ops.torch = saved


class ErgoMirror:
    """ErgoForCausalLM (model.py) at TP=1, PP=1 on one sequence. With `layers`, only those layers' weights (and the
    norm that follows each) are loaded, for `layer_from` on a real checkpoint."""

    def __init__(self, model_dir: str, dtype: torch.dtype = torch.float32, max_pos: int = 4096, layers=None):
        self.config = c = load_config(model_dir)
        self.dtype = dtype
        names = None
        if layers is not None:
            with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
                wmap = json.load(f)["weight_map"]
            names = {k for k in wmap if k.split(".")[:2] in [["layers", str(i)] for i in layers]}
            names |= {f"layers.{i + 1}.attention_norm.weight" if i + 1 < c.num_hidden_layers else "norm.weight"
                      for i in layers}
        self.p = load_params(model_dir, c, dtype, names)
        self.eps = c.rms_norm_eps
        self.L = c.num_hidden_layers
        self.nh, self.nkv, self.D = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.q_size, self.kv_size = self.nh * self.D, self.nkv * self.D
        self.rope = InterleavedRope(self.D, c.rope_theta, max_pos)  # built per local layer in the plugin; stateless
        self.top_k = c.num_experts_per_tok
        self.scaling = c.moe_routed_scaling_factor or 1.0
        self.routes: dict[int, torch.Tensor] = {}  # layer -> top-k expert ids [T, k], for the tests

    def w(self, i: int, name: str) -> torch.Tensor:
        return self.p[f"model.layers.{i}.{name}"]

    # ---- model.py: ErgoAttention ------------------------------------------------------------------------------------
    def attention(self, i: int, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        c = self.config
        is_local = c.is_local_layer(i)
        scale = c.head_dim ** -0.5
        if not is_local and c.global_attention_scale is not None:
            scale *= c.global_attention_scale
        qkv = linear(x, self.w(i, "attention.wqkv.weight"))
        q, k = self._qk_norm_rope(i, positions, qkv, is_local)
        v = qkv[:, self.q_size + self.kv_size:].contiguous()
        o = vllm_attention(q, k, v, self.nh, self.nkv, self.D, scale,
                           c.local_attention_window if is_local else None)
        return linear(o, self.w(i, "attention.wo.weight"))

    def _qk_norm_rope(self, i, positions, qkv, is_local):
        """ErgoAttention._qk_norm_rope, torch path."""
        T = qkv.shape[0]
        q, k = qkv[:, :self.q_size], qkv[:, self.q_size:self.q_size + self.kv_size]
        q = rms_norm(q.reshape(T, self.nh, self.D), self.w(i, "attention.q_norm_weight"), self.eps)
        k = rms_norm(k.reshape(T, self.nkv, self.D), self.w(i, "attention.k_norm_weight"), self.eps)
        if is_local:
            q, k = self.rope(positions, q), self.rope(positions, k)
        return q.to(qkv.dtype).reshape(T, self.q_size), k.to(qkv.dtype).reshape(T, self.kv_size)

    # ---- model.py: ErgoMLP --------------------------------------------------------------------------------------------
    def mlp(self, i: int, x: torch.Tensor) -> torch.Tensor:
        h = linear(x, self.w(i, "feed_forward.up.weight"))
        return linear(relu2(h), self.w(i, "feed_forward.down.weight"))

    # ---- moe.py: ErgoMoE ----------------------------------------------------------------------------------------------
    def route(self, i: int, x: torch.Tensor):
        """ErgoMoE.route, torch path."""
        logits = torch.matmul(x.float(), self.w(i, "feed_forward.gate_weight").float().t())
        scores = torch.sigmoid(logits)
        _, ids = torch.topk(scores + self.w(i, "feed_forward.router_bias"), self.top_k, dim=-1, sorted=False)
        w = scores.gather(1, ids)
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-20) * self.scaling
        return w.float().contiguous(), ids.to(torch.int32).contiguous()

    def experts(self, i: int, x: torch.Tensor, topk_w: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        """ErgoXpuFusedMoe.__call__ one route at a time: GEMM1 -> ReLU^2 -> GEMM2, each rounded to the activation dtype,
        then the expert's output RMSNorm rounded to it (`_norm_gather`; the Triton gather rounds to BF16), weighted and
        summed in FP32 (Triton `expert_norm_gather`) and rounded once."""
        w13, w13_s = self.w(i, "feed_forward.w13"), self.w(i, "feed_forward.w13_scale")
        w2, w2_s = self.w(i, "feed_forward.w2"), self.w(i, "feed_forward.w2_scale")
        norm_scale = self.w(i, "feed_forward.expert_output_norm_scale")
        out = torch.zeros(x.shape, dtype=torch.float32)
        for e in topk_ids.unique().tolist():
            rows, slots = (topk_ids == e).nonzero(as_tuple=True)
            h = relu2(linear(x[rows], deq_mxfp4(w13[e], w13_s[e])))
            y = linear(h, deq_mxfp4(w2[e], w2_s[e]))
            y = rms_norm(y, norm_scale[e], self.eps).to(x.dtype)
            out.index_add_(0, rows, topk_w[rows, slots, None] * y.float())
        return out.to(x.dtype)

    def moe(self, i: int, x: torch.Tensor):
        """ErgoMoE.forward: (routed_sum, shared_pre_norm)."""
        up = linear(x, self.w(i, "feed_forward.shared_up_proj.weight"))
        shared = linear(relu2(up), self.w(i, "feed_forward.shared_down_proj.weight"))
        topk_w, topk_ids = self.route(i, x)
        self.routes[i] = topk_ids
        routed = self.experts(i, x.contiguous(), topk_w, topk_ids)
        return routed, shared

    # ---- model.py: ErgoDecoderLayer -------------------------------------------------------------------------------------
    def layer(self, i, positions, residual, attn_input, next_norm_weight):
        ab, ar = residual_coefficients(self.w(i, "post_attention_residual_scale"))
        fb, fr = residual_coefficients(self.w(i, "post_ffn_residual_scale"))
        attn_out = self.attention(i, positions, attn_input)
        residual, ffn_input = ops.residual_norm_torch(
            attn_out, residual, self.w(i, "post_attention_norm_weight"), ab, ar, self.w(i, "ffn_norm_weight"),
            self.eps, self.dtype)
        shared = shared_scale = None
        if self.config.is_moe_layer(i):
            out, shared = self.moe(i, ffn_input)
            shared_scale = self.w(i, "feed_forward.shared_expert_output_norm_scale")
        else:
            out = self.mlp(i, ffn_input)
        return ops.residual_norm_torch(out, residual, self.w(i, "post_ffn_norm_weight"), fb, fr, next_norm_weight,
                                       self.eps, self.dtype, shared=shared, shared_scale=shared_scale)

    # ---- model.py: ErgoModel.forward + ErgoForCausalLM.compute_logits -----------------------------------------------
    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, pin_shared_rounding: bool = True):
        """input_ids [T] -> (logits [T, vocab], FP32 residual stream after each layer). With `pin_shared_rounding`
        False, the shared-expert sum is rounded to BF16 as the plugin does even when the mirror runs in FP32."""
        positions = torch.arange(input_ids.shape[0])
        residual = self.p["model.embed_tokens.weight"][input_ids].float()
        hidden = rms_norm(residual, self.w(0, "attention_norm_weight"), self.eps).to(self.dtype)
        residuals = []
        pin = shared_add_rounding(self.dtype) if pin_shared_rounding else contextlib.nullcontext()
        with pin:
            for i in range(self.L):
                next_w = self.w(i + 1, "attention_norm_weight") if i + 1 < self.L else self.p["model.norm_weight"]
                residual, hidden = self.layer(i, positions, residual, hidden, next_w)
                residuals.append(residual)
        return linear(hidden, self.p["lm_head.weight"]), residuals

    @torch.no_grad()
    def layer_from(self, i: int, residual: torch.Tensor) -> torch.Tensor:
        """Layer i alone on a given FP32 residual stream input: its attention_norm, then the layer. Returns the residual
        stream after it."""
        positions = torch.arange(residual.shape[0])
        attn_input = rms_norm(residual, self.w(i, "attention_norm_weight"), self.eps).to(self.dtype)
        next_w = self.w(i + 1, "attention_norm_weight") if i + 1 < self.L else self.p["model.norm_weight"]
        return self.layer(i, positions, residual.float(), attn_input, next_w)[0]

    @torch.no_grad()
    def logits_from(self, residual: torch.Tensor) -> torch.Tensor:
        """The final norm and LM head on a given FP32 residual stream (model.py ErgoModel.forward's last
        residual_norm, then compute_logits)."""
        hidden = rms_norm(residual.float(), self.p["model.norm_weight"], self.eps).to(self.dtype)
        return linear(hidden, self.p["lm_head.weight"])
