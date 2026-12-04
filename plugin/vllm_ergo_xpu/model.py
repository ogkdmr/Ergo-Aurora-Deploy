"""Ergo for vLLM on Intel XPU, ported from vLLM PR #71117 (nvidia/model.py).

Differences from upstream: plain-torch qk-norm/RoPE/residual ops, the XPU MXFP4
MoE kernel with a per-expert norm hook (moe.py), manual EP inside the TP group,
and pipeline parallelism (only the fp32 residual crosses stage boundaries).
"""

from collections.abc import Iterable
from functools import partial

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_rank
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import PPMissingLayer, make_layers
from vllm.sequence import IntermediateTensors

from . import nan_check, ops
from .moe import ErgoMoE
from .ops import InterleavedRope, relu2, residual_coefficients, residual_norm, rms_norm, scope


def _p(*shape, dtype=torch.float32):
    return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)


class ErgoAttention(nn.Module):
    def __init__(self, config, layer_id, cache_config, max_pos, prefix):
        super().__init__()
        self.layer_id = layer_id
        self.head_dim = config.head_dim
        self.eps = config.rms_norm_eps
        is_local = config.is_local_layer(layer_id)
        self.wqkv = QKVParallelLinear(
            config.hidden_size, config.head_dim, config.num_attention_heads,
            config.num_key_value_heads, bias=False, prefix=f"{prefix}.wqkv")
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim, config.hidden_size,
            bias=False, prefix=f"{prefix}.wo")
        self.nh, self.nkv = self.wqkv.num_heads, self.wqkv.num_kv_heads
        self.q_size, self.kv_size = self.nh * self.head_dim, self.nkv * self.head_dim
        self.q_norm_weight = _p(config.head_dim)
        self.k_norm_weight = _p(config.head_dim)
        # Local layers: interleaved RoPE + sliding window; global: NoPE, full.
        self.rope = InterleavedRope(config.head_dim, config.rope_theta, max_pos) if is_local else None
        scale = config.head_dim ** -0.5
        if not is_local and config.global_attention_scale is not None:
            scale *= config.global_attention_scale
        self.attn = Attention(
            self.nh, config.head_dim, scale, num_kv_heads=self.nkv,
            cache_config=cache_config,
            per_layer_sliding_window=config.local_attention_window if is_local else None,
            prefix=f"{prefix}.attn")

    def forward(self, positions, x):
        with scope("attn_wqkv"):
            qkv, _ = self.wqkv(x)
        if nan_check.ENABLED:
            nan_check.check(self.layer_id, "attn.qkv", {"qkv": qkv}, inputs={"x": x},
                            replay=partial(self.wqkv, x))
        with scope("attn_qknorm_rope"):
            q, k = self._qk_norm_rope(positions, qkv)
            v = qkv[:, self.q_size + self.kv_size:].contiguous()
        if nan_check.ENABLED:
            nan_check.check(self.layer_id, "attn.qk_norm_rope", {"q": q, "k": k}, inputs={"qkv": qkv},
                            replay=partial(self._qk_norm_rope, positions, qkv))
        with scope("attn_core"):
            o = self.attn(q, k, v)
        if nan_check.ENABLED:  # never replayed: the op writes K and V into the KV cache, and a rerun would
            # overwrite this step's write, hiding a faulty one and changing later steps
            nan_check.check(self.layer_id, "attn.core", {"o": o}, inputs={"q": q, "k": k, "v": v},
                            extra=partial(nan_check.kv_cache_report, self.attn),
                            note="attention also reads the KV cache, scanned below")
        with scope("attn_wo_allreduce"):
            out, _ = self.wo(o)
        if nan_check.ENABLED:
            nan_check.check(self.layer_id, "attn.wo", {"out": out}, inputs={"o": o},
                            note="its GEMM is followed by a TP all-reduce: see the other ranks' reports")
        return out

    def _qk_norm_rope(self, positions, qkv):
        """Per-head RMSNorm of q and k, then RoPE on local layers. Returns
        contiguous q [T, nh*D], k [T, nkv*D] in the model dtype."""
        cos, sin = self.rope.tables(qkv.device) if self.rope is not None else (None, None)
        if ops.USE_TRITON:
            from .triton_ops import qk_norm_rope

            return qk_norm_rope(qkv, self.nh, self.nkv, self.head_dim, self.q_norm_weight,
                                self.k_norm_weight, self.eps, positions, cos, sin)
        T = qkv.shape[0]
        q, k = qkv[:, :self.q_size], qkv[:, self.q_size:self.q_size + self.kv_size]
        q = rms_norm(q.reshape(T, self.nh, self.head_dim), self.q_norm_weight, self.eps)
        k = rms_norm(k.reshape(T, self.nkv, self.head_dim), self.k_norm_weight, self.eps)
        if self.rope is not None:
            q, k = self.rope(positions, q), self.rope(positions, k)
        return q.to(qkv.dtype).reshape(T, self.q_size), k.to(qkv.dtype).reshape(T, self.kv_size)


class ErgoMLP(nn.Module):
    def __init__(self, config, prefix, layer_id=None):
        super().__init__()
        self.layer_id = layer_id
        n = config.first_dense_intermediate_size
        self.up = ColumnParallelLinear(config.hidden_size, n, bias=False, prefix=f"{prefix}.up")
        self.down = RowParallelLinear(n, config.hidden_size, bias=False, prefix=f"{prefix}.down")

    def forward(self, x):
        h, _ = self.up(x)
        if nan_check.ENABLED:
            nan_check.check(self.layer_id, "mlp.up", {"h": h}, inputs={"x": x}, replay=partial(self.up, x))
        out, _ = self.down(relu2(h))
        if nan_check.ENABLED:
            nan_check.check(self.layer_id, "mlp.down", {"out": out}, inputs={"h": h},
                            note="its GEMM is followed by a TP all-reduce: see the other ranks' reports")
        return out


class ErgoDecoderLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, layer_id: int, prefix: str):
        super().__init__()
        config = vllm_config.model_config.hf_config
        H = config.hidden_size
        self.layer_id = layer_id
        self.eps = config.rms_norm_eps
        self.dtype = vllm_config.model_config.dtype
        self.attention_norm_weight = _p(H)
        self.attention = ErgoAttention(
            config, layer_id, vllm_config.cache_config,
            vllm_config.model_config.max_model_len, f"{prefix}.attention")
        self.post_attention_norm_weight = _p(H)
        self.post_attention_residual_scale = _p(H)
        self.ffn_norm_weight = _p(H)
        self.is_moe = config.is_moe_layer(layer_id)
        self.feed_forward = (ErgoMoE(config, prefix=f"{prefix}.feed_forward", layer_id=layer_id) if self.is_moe
                             else ErgoMLP(config, prefix=f"{prefix}.feed_forward", layer_id=layer_id))
        self.post_ffn_norm_weight = _p(H)
        self.post_ffn_residual_scale = _p(H)
        self._coefs = None

    def coefs(self):
        if self._coefs is None:
            self._coefs = (residual_coefficients(self.post_attention_residual_scale),
                           residual_coefficients(self.post_ffn_residual_scale))
        return self._coefs

    def forward(self, positions, residual, attn_input, next_norm_weight):
        (ab, ar), (fb, fr) = self.coefs()
        attn_out = self.attention(positions, attn_input)
        if nan_check.ENABLED:
            residual_in = residual
        with scope("residual_norm"):
            residual, ffn_input = residual_norm(
                attn_out, residual,
                self.post_attention_norm_weight, ab, ar, self.ffn_norm_weight,
                self.eps, self.dtype)
        if nan_check.ENABLED:
            nan_check.check(self.layer_id, "residual_norm.attn", {"residual": residual, "ffn_input": ffn_input},
                            inputs={"attn_out": attn_out, "residual_in": residual_in},
                            replay=partial(residual_norm, attn_out, residual_in, self.post_attention_norm_weight,
                                           ab, ar, self.ffn_norm_weight, self.eps, self.dtype))
        shared = shared_scale = None
        if self.is_moe:
            out, shared = self.feed_forward(ffn_input)
            shared_scale = self.feed_forward.shared_expert_output_norm_scale
        else:
            out = self.feed_forward(ffn_input)
        if nan_check.ENABLED:
            residual_in = residual
        with scope("residual_norm"):
            residual, hidden = residual_norm(out, residual, self.post_ffn_norm_weight, fb, fr,
                                             next_norm_weight, self.eps, self.dtype,
                                             shared=shared, shared_scale=shared_scale)
        if nan_check.ENABLED:
            nan_check.check(self.layer_id, "residual_norm.ffn", {"residual": residual, "next_hidden": hidden},
                            inputs={"ffn_out": out, "shared": shared, "residual_in": residual_in},
                            replay=partial(residual_norm, out, residual_in, self.post_ffn_norm_weight, fb, fr,
                                           next_norm_weight, self.eps, self.dtype, shared=shared,
                                           shared_scale=shared_scale))
        return residual, hidden


class ErgoModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.dtype = vllm_config.model_config.dtype
        self.eps = config.rms_norm_eps
        pp = get_pp_group()
        if pp.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size, config.hidden_size, params_dtype=torch.float32,
                prefix=f"{prefix}.embed_tokens")
        else:
            self.embed_tokens = PPMissingLayer()
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: ErgoDecoderLayer(vllm_config, int(prefix.split(".")[-1]), prefix),
            prefix=f"{prefix}.layers")
        self.norm_weight = _p(config.hidden_size) if pp.is_last_rank else None
        if nan_check.ENABLED:
            nan_check.configure(pp.rank_in_group, get_tensor_model_parallel_rank())

    def embed_input_ids(self, input_ids):
        return self.embed_tokens(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        pp = get_pp_group()
        if nan_check.ENABLED:
            nan_check.begin_pass(positions)
        if pp.is_first_rank:
            if inputs_embeds is None:
                inputs_embeds = self.embed_input_ids(input_ids)
            residual = inputs_embeds.float()
        else:
            residual = intermediate_tensors["residual"]
        if nan_check.ENABLED:
            nan_check.check(self.start_layer, "embed" if pp.is_first_rank else "pp_input", {"residual": residual},
                            note="the embedding rows" if pp.is_first_rank else
                            "received from the previous pipeline stage: compare its last residual_norm.ffn")
        hidden = rms_norm(residual, self.layers[self.start_layer].attention_norm_weight,
                          self.eps).to(self.dtype)
        if nan_check.ENABLED:
            nan_check.check(self.start_layer, "attention_norm", {"hidden": hidden}, inputs={"residual": residual})
        for i in range(self.start_layer, self.end_layer):
            if i + 1 < self.end_layer:
                next_w = self.layers[i + 1].attention_norm_weight
            elif pp.is_last_rank:
                next_w = self.norm_weight
            else:
                next_w = None  # the next stage applies its own attention_norm
            residual, hidden = self.layers[i](positions, residual, hidden, next_w)
        if not pp.is_last_rank:
            return IntermediateTensors({"residual": residual})
        if nan_check.ENABLED:
            nan_check.check(self.end_layer - 1, "final_norm", {"hidden": hidden}, inputs={"residual": residual})
        return hidden


class ErgoForCausalLM(nn.Module, SupportsPP):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.model_path = vllm_config.model_config.model
        self.model = ErgoModel(vllm_config=vllm_config, prefix="model")
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size,
                                          prefix="lm_head")
            self.logits_processor = LogitsProcessor(config.vocab_size)
        else:
            self.lm_head = PPMissingLayer()

    def make_empty_intermediate_tensors(self, batch_size, dtype, device):
        return IntermediateTensors({"residual": torch.zeros(
            (batch_size, self.config.hidden_size), dtype=torch.float32, device=device)})

    def embed_input_ids(self, input_ids):
        return self.model.embed_input_ids(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None,
                **kwargs):
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states):
        logits = self.logits_processor(self.lm_head, hidden_states)
        if nan_check.ENABLED and logits is not None:
            nan_check.check(self.model.end_layer - 1, "logits", {"logits": logits}, inputs={"hidden": hidden_states},
                            rows="other", note="the LM head and its TP gather")
        return logits

    # ---- weights ---------------------------------------------------------
    _LAYER_MAP = {
        "attention_norm.weight": "attention_norm_weight",
        "post_attention_norm.weight": "post_attention_norm_weight",
        "post_attention_residual.scale": "post_attention_residual_scale",
        "ffn_norm.weight": "ffn_norm_weight",
        "post_ffn_norm.weight": "post_ffn_norm_weight",
        "post_ffn_residual.scale": "post_ffn_residual_scale",
        "attention.q_norm.weight": "attention.q_norm_weight",
        "attention.k_norm.weight": "attention.k_norm_weight",
    }

    def _wanted(self, name: str) -> bool:
        pp, m = get_pp_group(), self.model
        if name == "tok_embeddings.weight":
            return pp.is_first_rank
        if name in ("norm.weight", "output.weight"):
            return pp.is_last_rank
        return m.start_layer <= int(name.split(".")[1]) < m.end_layer

    def _iter_local_weights(self):
        """Read only this rank's tensors (and only its local experts) straight
        from the shards, instead of vLLM materializing all 626 GB per rank."""
        import json
        import os

        from safetensors import safe_open

        wmap = json.load(open(os.path.join(self.model_path, "model.safetensors.index.json")))["weight_map"]
        by_file: dict[str, list[str]] = {}
        for name, f in wmap.items():
            if self._wanted(name):
                by_file.setdefault(f, []).append(name)
        expert_keys = ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale",
                       "expert_output_norm.scale")
        for f in sorted(by_file):
            with safe_open(os.path.join(self.model_path, f), framework="pt") as fh:
                for name in by_file[f]:
                    sub = name.split(".feed_forward.", 1)[-1]
                    if ".feed_forward." in name and sub in expert_keys:
                        ff = self.model.layers[int(name.split(".")[1])].feed_forward
                        lo = ff.first_expert
                        yield name, fh.get_slice(name)[lo:lo + ff.n_local], True
                    else:
                        yield name, fh.get_tensor(name), False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        del weights  # unused: see _iter_local_weights
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        m = self.model

        def load(pname, w):
            param = params[pname]
            getattr(param, "weight_loader", default_weight_loader)(param, w)
            loaded.add(pname)

        for name, w, pre_sliced in self._iter_local_weights():
            if name == "tok_embeddings.weight":
                load("model.embed_tokens.weight", w)
                continue
            if name in ("norm.weight", "output.weight"):
                load("model.norm_weight" if name == "norm.weight" else "lm_head.weight", w)
                continue
            _, idx, rest = name.split(".", 2)
            idx = int(idx)
            layer = m.layers[idx]
            pre = f"model.layers.{idx}."
            if rest in self._LAYER_MAP:
                load(pre + self._LAYER_MAP[rest], w)
            elif rest.startswith("feed_forward.") and layer.is_moe:
                sub = rest[len("feed_forward."):]
                attr = layer.feed_forward.load_ckpt_weight(sub, w, pre_sliced)
                loaded.add(pre + "feed_forward." + attr)
            else:  # attention.wqkv/wo, dense feed_forward.up/down
                load(pre + rest, w)
        missing = set(params) - loaded
        if missing:
            raise RuntimeError(f"Ergo: {len(missing)} params not loaded, e.g. {sorted(missing)[:5]}")
        return loaded
