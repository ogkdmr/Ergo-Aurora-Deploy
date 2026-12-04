#!/usr/bin/env python
"""Prompt logprobs of the real Ergo checkpoint from Hugging Face transformers' modules, run one layer at a time on one
device, and their comparison with a vLLM endpoint's `prompt_logprobs` for the same token ids (issue #6).

The reference is transformers' own Ergo code (>= 5.26.0): ErgoDecoderLayer, ErgoRotaryEmbedding, its causal and
sliding-window masks, ErgoRMSNorm and the FP32-output LM head, with the checkpoint's tensors renamed and transposed by
transformers' conversion mapping for Ergo and the MXFP4 experts dequantized by its `convert_moe_packed_tensors`
(BF16-exact). As `from_pretrained(..., dtype=torch.bfloat16)` would: BF16 branches, FP32 residual stream, norms,
gates and router, FP32 logits; Hub kernels off, eager experts, SDPA attention. One layer is resident at a time (an MoE
layer is ~35 GB with its 256 experts in BF16), then the LM head (4 GiB, plus an 8 GiB FP32 copy in its matmul).

A tile cannot hold the reference while vLLM serves on the node, so it runs in two steps. The reference needs
transformers >= 5.26.0 (the ergo-ref venv over the frameworks module), not vLLM or the plugin:
  # 1. The reference, on one tile with nothing else on the node: per-position top-k logprobs (~10 min from Lustre).
  zsh -c 'source /etc/zsh.zshrc.local; module load frameworks; ZE_AFFINITY_MASK=0 \
      ~/.venvs/ergo-ref/bin/python scripts/hf_reference_logits.py --out logs/hf_ref.json' > logs/hf_ref.log 2>&1
  # 2. With `vllm serve` up (its default --max-logprobs 20 >= --top-k), any python 3.10+:
  python scripts/hf_reference_logits.py --reference logs/hf_ref.json --endpoint http://localhost:8000 \
      --out logs/hf_vs_vllm.json

vLLM's prompt_logprobs[j] is log P(token j | tokens < j), the reference's position j - 1. The comparison reports per
prompt and overall: top-1 agreement (the same argmax), |delta logprob| of the actual next token (mean, max) and of the
tokens in both top-k lists. A request vLLM fails (e.g. HTTP 400 for a NaN logprob) is reported in its prompt's row,
and the exit status is then 1. Stdlib only outside the reference step, so it can run anywhere.
"""
import argparse
import contextlib
import json
import math
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = os.environ.get("MODEL", "/lus/flare/projects/ModCon/ogokdemir/models/Ergo")
REPO = Path(__file__).resolve().parents[1]
# Short prompts (each <= 64 tokens after tokenization) plus, by default, one longer than the 512-token window.
PROMPTS = [
    {"text": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n        return n\n"
             "    return fibonacci(n - 1) + fibonacci(n - 2)\n\n\ndef main():\n    for i in range(10):\n"},
    {"text": "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is"},
    {"text": "Aurora is an exascale supercomputer at Argonne National Laboratory. Each node has six Intel Data Center"
             " GPU Max 1550 GPUs, each with two tiles, and two Intel Xeon CPU Max 9470"},
    {"chat": [{"role": "system", "content": "Answer briefly."},
              {"role": "user", "content": "What is 17 * 23? Answer with the number only."}]},
    {"text": "import torch\n\nx = torch.randn(4, 8)\ny = x @ x.T\nprint(y.shape)  # torch.Size(["},
]


# ---- the reference: transformers' modules, one layer at a time ----------------------------------------------------
def _device_module(device):
    import torch

    return getattr(torch, device.type, None) if device.type != "cpu" else None


def _sync(device):
    mod = _device_module(device)
    if mod is not None:
        mod.synchronize()


@contextlib.contextmanager
def _default_dtype(dtype):
    import torch

    saved = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(saved)


_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "U8": "uint8", "I8": "int8", "I32": "int32",
           "I64": "int64"}


def _pread(path: str, offset: int, buf: bytearray, pool: ThreadPoolExecutor, chunk: int = 64 << 20) -> None:
    """Fill `buf` from `path` at `offset` with parallel reads of `chunk` bytes."""
    def read(start):
        view = memoryview(buf)[start:start + chunk]
        with open(path, "rb", buffering=0) as f:
            f.seek(offset + start)
            done = 0
            while done < len(view):
                n = f.readinto(view[done:])
                if not n:
                    raise EOFError(f"{path}: short read at {offset + start + done}")
                done += n

    for fut in [pool.submit(read, start) for start in range(0, len(buf), chunk)]:
        fut.result()


def read_tensors(path: str, names, pool: ThreadPoolExecutor) -> dict:
    """Tensors `names` of a safetensors file, as views of buffers filled by parallel reads: a cold Lustre file gives
    one sequential reader ~0.4 GB/s and eight ~2.2 GB/s (login node). Adjacent tensors share one read."""
    import torch

    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    spans = []  # [begin, end, names] of contiguous runs of wanted tensors
    for name in sorted(names, key=lambda k: header[k]["data_offsets"][0]):
        begin, end = header[name]["data_offsets"]
        if spans and spans[-1][1] == begin:
            spans[-1][1] = end
            spans[-1][2].append(name)
        else:
            spans.append([begin, end, [name]])
    out = {}
    for begin, end, run in spans:
        buf = bytearray(end - begin)
        _pread(path, 8 + n + begin, buf, pool)
        for name in run:
            info = header[name]
            lo, hi = info["data_offsets"]
            dtype = getattr(torch, _DTYPES[info["dtype"]])
            count = (hi - lo) // torch.empty((), dtype=dtype).element_size()
            out[name] = torch.frombuffer(buf, dtype=dtype, count=count, offset=lo - begin).view(info["shape"])
    return out


class Checkpoint:
    """The checkpoint's tensors by layer, read in parallel one layer ahead of use, and transformers' Ergo conversion
    mapping."""

    def __init__(self, model_dir: str, readers: int = 8):
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.core_model_loading import WeightConverter, WeightRenaming

        self.dir = model_dir
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            self.wmap = json.load(f)["weight_map"]
        mapping = get_checkpoint_conversion_mapping("ergo")
        self.renamings = [t for t in mapping if isinstance(t, WeightRenaming)]
        self.converters = [t for t in mapping if isinstance(t, WeightConverter)]
        self._readers = ThreadPoolExecutor(readers)
        self._prefetch = ThreadPoolExecutor(1)
        self._next = {}

    def close(self):
        self._prefetch.shutdown()
        self._readers.shutdown()

    def tensors(self, names) -> dict:
        by_file = {}
        for name in names:
            by_file.setdefault(self.wmap[name], []).append(name)
        out = {}
        for fname, part in by_file.items():
            out.update(read_tensors(os.path.join(self.dir, fname), part, self._readers))
        return out

    def layer_names(self, layer: int) -> list[str]:
        return sorted(k for k in self.wmap if k.startswith(f"layers.{layer}."))

    def layer(self, layer: int, prefetch: int | None = None) -> dict:
        """Layer `layer`'s tensors; starts reading layer `prefetch` in the background."""
        fut = self._next.pop(layer, None) or self._prefetch.submit(self.tensors, self.layer_names(layer))
        if prefetch is not None and prefetch not in self._next:
            self._next[prefetch] = self._prefetch.submit(self.tensors, self.layer_names(prefetch))
        return fut.result()

    def rows(self, name, ids):
        """Rows `ids` of a 2-D tensor, without reading the rest (the 8 GiB FP32 embedding table)."""
        from safetensors import safe_open

        with safe_open(os.path.join(self.dir, self.wmap[name]), framework="pt") as f:
            sl = f.get_slice(name)
            return {i: sl[i:i + 1][0] for i in sorted(set(ids))}

    def hf_name(self, name, tensor):
        """transformers' rename of a checkpoint tensor and its conversion ops (the [in, out] transposes)."""
        from transformers.core_model_loading import rename_source_key

        hf, pattern = rename_source_key(name, self.renamings, self.converters)
        if pattern is not None:
            conv = next(c for c in self.converters if pattern in c.source_patterns)
            for op in conv.operations:
                out = op.convert({pattern: [tensor]}, source_patterns=conv.source_patterns,
                                 target_patterns=conv.target_patterns)
                tensor = next(iter(out.values()))
        return hf, tensor


def _materialize(module, device):
    """A module built on the meta device, allocated on `device` (contents unset)."""
    module.to_empty(device=device)
    return module


def build_layer(ckpt: Checkpoint, config, layer: int, device, expert_chunk: int = 16, prefetch: int | None = None):
    """transformers' ErgoDecoderLayer `layer` with the checkpoint's weights, on `device`."""
    import torch
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors
    from transformers.models.ergo import modeling_ergo as me

    with torch.device("meta"), _default_dtype(torch.bfloat16):  # from_pretrained(dtype=bfloat16)'s defaults
        module = me.ErgoDecoderLayer(config, layer)
    _materialize(module, device)
    targets = dict(module.named_parameters()) | dict(module.named_buffers())
    prefix = f"model.layers.{layer}."
    loaded = set()
    tensors = ckpt.layer(layer, prefetch)
    for name in sorted(tensors):
        if name.endswith("_scale") and name[: -len("_scale")] in tensors:
            continue  # an MXFP4 scale, consumed with its codes
        tensor = tensors[name]
        if name + "_scale" in tensors:  # MXFP4 expert stack [E, out, in/2] + [E, out, in/32] -> HF's [E, in, out]
            hf, _ = ckpt.hf_name(name, tensor)
            dst = targets[hf.removeprefix(prefix)]
            scales = tensors[name + "_scale"]
            E, out_dim, half_in = tensor.shape
            for e0 in range(0, E, expert_chunk):  # convert_moe_packed_tensors is per expert; chunks bound its memory
                q = tensor[e0:e0 + expert_chunk].to(device)
                s = scales[e0:e0 + expert_chunk].to(device)
                dst.data[e0:e0 + expert_chunk] = convert_moe_packed_tensors(
                    q.view(q.shape[0], out_dim, half_in // 16, 16), s, dtype=dst.dtype)
            del q, s
        else:
            hf, tensor = ckpt.hf_name(name, tensor)
            dst = targets[hf.removeprefix(prefix)]
            assert dst.shape == tensor.shape, (name, hf, tuple(dst.shape), tuple(tensor.shape))
            dst.data.copy_(tensor)
        loaded.add(hf.removeprefix(prefix))
    persistent = set(module.state_dict())
    missing = persistent - loaded
    assert not missing and loaded <= persistent, (layer, sorted(missing), sorted(loaded - persistent))
    for m in module.modules():  # non-persistent buffers to_empty left unset (none in the released config)
        if isinstance(m, me.ErgoAttention) and m.qk_scale is not None:
            m.qk_scale.fill_(config.global_attention_scale ** 0.5)
    return module.eval()


def hf_reference(model_dir: str, prompts: list[list[int]], device: str = "xpu", top_k: int = 5,
                 log=print) -> list[list[dict]]:
    """Per prompt, per position j: the reference's top-k next tokens and the logprob of token j + 1."""
    import torch
    from transformers import ErgoConfig
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.ergo import modeling_ergo as me

    dev = torch.device(device)
    config = ErgoConfig.from_pretrained(model_dir, attn_implementation="sdpa", experts_implementation="eager")
    ckpt = Checkpoint(model_dir)
    t0 = time.time()
    rows = ckpt.rows("tok_embeddings.weight", [t for p in prompts for t in p])
    with torch.no_grad():
        states = [torch.stack([rows[t] for t in p]).float()[None].to(dev) for p in prompts]  # nn.Embedding lookup
        rotary = me.ErgoRotaryEmbedding(config).to(dev)
        ctx = []
        for x in states:
            position_ids = torch.arange(x.shape[1], device=dev)[None]
            kw = {"config": config, "inputs_embeds": x, "attention_mask": None, "cache": None,
                  "position_ids": position_ids}  # as ErgoModel.forward
            masks = {"full_attention": create_causal_mask(**kw),
                     "sliding_attention": create_sliding_window_causal_mask(**kw)}
            pos_emb = {t: rotary(x, position_ids, t) for t in rotary.rope_type}
            ctx.append((position_ids, masks, pos_emb))
        log(f"embeddings for {len(prompts)} prompts ({sum(map(len, prompts))} tokens): {time.time() - t0:.1f} s")
        mod = _device_module(dev)
        for i, layer_type in enumerate(config.layer_types):
            t = time.time()
            nxt = i + 1 if i + 1 < config.num_hidden_layers else None
            layer = build_layer(ckpt, config, i, dev, prefetch=nxt)  # waits for the read, dequantizes on `dev`
            _sync(dev)
            t_load = time.time() - t
            for k, (position_ids, masks, pos_emb) in enumerate(ctx):  # ErgoModel.forward's layer loop
                states[k] = layer(states[k], attention_mask=masks[layer_type],
                                  position_embeddings=pos_emb.get(layer_type), position_ids=position_ids)
            _sync(dev)
            del layer
            peak = ""
            if mod is not None:
                peak = f", peak {mod.max_memory_allocated() / 2**30:.1f} GiB"
                mod.empty_cache()
                mod.reset_peak_memory_stats()
            log(f"layer {i:2d} ({layer_type}, {config.mlp_layer_types[i]}): load {t_load:.1f} s, "
                f"forward {time.time() - t - t_load:.1f} s{peak}")
        with torch.device("meta"), _default_dtype(torch.bfloat16):
            norm = me.ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            head = me.ErgoLinearWithFP32Output(config.hidden_size, config.vocab_size, cast_input_to_weight_dtype=True)
        top = ckpt.tensors(["norm.weight", "output.weight"])
        _materialize(norm, dev).weight.data.copy_(top["norm.weight"])
        _materialize(head, dev).weight.data.copy_(top["output.weight"])
        results = []
        for p, x in zip(prompts, states):
            logprobs = torch.log_softmax(head(norm(x))[0].float(), dim=-1)  # [T, V] FP32
            results.append(_positions(p, logprobs, top_k))
        log(f"total {time.time() - t0:.0f} s")
    ckpt.close()
    return results


def _positions(token_ids, logprobs, top_k):
    top = logprobs[:-1].topk(top_k, dim=-1)
    nxt = logprobs[:-1].gather(1, logprobs.new_tensor(token_ids[1:], dtype=int)[:, None])[:, 0]
    return [{"next": token_ids[j + 1], "next_logprob": nxt[j].item(),
             "top": [[i, v] for i, v in zip(top.indices[j].tolist(), top.values[j].tolist())]}
            for j in range(len(token_ids) - 1)]


def tokenize(model_dir: str, prompts: list[dict], max_tokens: int, long_tokens: int) -> list[dict]:
    """Token ids for each prompt ({"text"}, {"chat": messages} or {"token_ids"}), with transformers' Ergo tokenizer."""
    tokenizer = None

    def tok():
        nonlocal tokenizer
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_dir)
        return tokenizer

    out = []
    for p in prompts:
        if "token_ids" in p:
            ids = list(p["token_ids"])
        elif "chat" in p:
            ids = tok().apply_chat_template(p["chat"], add_generation_prompt=True, tokenize=True)
            ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        else:
            ids = tok()(p["text"], add_special_tokens=False)["input_ids"]
        out.append({**p, "token_ids": ids[:max_tokens]})
    if long_tokens:
        text = (REPO / "LICENSE").read_text()
        out.append({"text": f"LICENSE, first {long_tokens} tokens",
                    "token_ids": tok()(text, add_special_tokens=False)["input_ids"][:long_tokens]})
    return out


# ---- vLLM's prompt logprobs and the comparison (stdlib only) --------------------------------------------------------
def served_model(endpoint: str) -> str:
    with urllib.request.urlopen(endpoint.rstrip("/") + "/v1/models", timeout=60) as r:
        return json.load(r)["data"][0]["id"]


def fetch_prompt_logprobs(endpoint: str, model: str, token_ids: list[int], top_k: int, timeout: float = 600):
    """vLLM /v1/completions with `prompt_logprobs`: the raw list (None first, then {token id: {logprob, rank, ...}})."""
    body = {"model": model, "prompt": token_ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": top_k}
    req = urllib.request.Request(endpoint.rstrip("/") + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        choice = json.load(r)["choices"][0]
    if choice.get("prompt_logprobs") is None:
        raise RuntimeError("the response has no prompt_logprobs")
    return choice["prompt_logprobs"]


def vllm_positions(prompt_logprobs: list, token_ids: list[int], top_k: int) -> list[dict]:
    """vLLM's prompt logprobs in the reference's format. Entry j + 1 predicts token j + 1 from tokens <= j; it holds
    the top-k tokens (rank 1..k) and the actual token, whatever its rank."""
    if len(prompt_logprobs) != len(token_ids) or prompt_logprobs[0] is not None:
        raise ValueError(f"expected {len(token_ids)} entries starting with None, got {len(prompt_logprobs)}")
    out = []
    for j, entry in enumerate(prompt_logprobs[1:]):
        entry = {int(k): v for k, v in entry.items()}
        nxt = token_ids[j + 1]
        top = sorted((v["rank"], k, v["logprob"]) for k, v in entry.items() if v["rank"] <= top_k)
        out.append({"next": nxt, "next_logprob": entry[nxt]["logprob"], "top": [[k, lp] for _, k, lp in top]})
    return out


def compare(ref: list[dict], other: list[dict]) -> dict:
    """Agreement of two runs' prompt logprobs, position by position."""
    if [p["next"] for p in ref] != [p["next"] for p in other]:
        raise ValueError("the two runs are for different token ids")
    top1 = [r["top"][0][0] == o["top"][0][0] for r, o in zip(ref, other)]
    d_next = [abs(r["next_logprob"] - o["next_logprob"]) for r, o in zip(ref, other)]
    d_top = []
    for r, o in zip(ref, other):
        theirs = dict((k, v) for k, v in o["top"])
        d_top += [abs(v - theirs[k]) for k, v in r["top"] if k in theirs]
    return {"positions": len(ref), "top1_agree": sum(top1) / len(top1),
            "next_mean": sum(d_next) / len(d_next), "next_max": max(d_next),
            "topk_mean": sum(d_top) / len(d_top) if d_top else math.nan,
            "topk_max": max(d_top) if d_top else math.nan, "topk_pairs": len(d_top),
            "top1_disagree_at": [j for j, ok in enumerate(top1) if not ok]}


def overall(rows: list[dict]) -> dict:
    """Position-weighted totals of `compare` rows (maxima over all)."""
    n = sum(r["positions"] for r in rows)
    pairs = sum(r["topk_pairs"] for r in rows)
    return {"positions": n,
            "top1_agree": sum(r["top1_agree"] * r["positions"] for r in rows) / n,
            "next_mean": sum(r["next_mean"] * r["positions"] for r in rows) / n,
            "next_max": max(r["next_max"] for r in rows),
            "topk_mean": sum(r["topk_mean"] * r["topk_pairs"] for r in rows if r["topk_pairs"]) / pairs
            if pairs else math.nan,
            "topk_max": max((r["topk_max"] for r in rows if r["topk_pairs"]), default=math.nan),
            "topk_pairs": pairs}


def request_error(e: Exception) -> str:
    """A failed vLLM request, with the server's own message when it sent one (e.g. a NaN logprob: HTTP 400)."""
    if isinstance(e, urllib.error.HTTPError):
        try:
            body = json.loads(e.read().decode())
            return f"HTTP {e.code}: {(body.get('error') or {}).get('message') or body}"[:300]
        except Exception:
            return f"HTTP {e.code}"
    return f"{type(e).__name__}: {e}"[:300]


def report(prompts: list[dict]) -> str:
    """One row per prompt (its `comparison`, or its `vllm_error`), then ALL over the compared ones."""
    head = f"{'prompt':<44}{'pos':>5}{'top1':>8}{'|dlp| next mean':>17}{'max':>8}{'top-k mean':>12}{'max':>8}"
    lines = [head]
    rows = [p["comparison"] for p in prompts if "comparison" in p]
    for p in prompts + ([{"text": "ALL", "comparison": overall(rows)}] if rows else []):
        name = p.get("text") or (json.dumps(p["chat"]) if "chat" in p else f"{len(p['token_ids'])} token ids")
        name = name[:42].replace("\n", " ")
        if "comparison" not in p:
            lines.append(f"{name:<44}ERROR {p.get('vllm_error')}")
            continue
        r = p["comparison"]
        lines.append(f"{name:<44}{r['positions']:>5}{r['top1_agree']:>8.1%}{r['next_mean']:>17.4f}"
                     f"{r['next_max']:>8.3f}{r['topk_mean']:>12.4f}{r['topk_max']:>8.3f}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=MODEL, help="checkpoint directory (default $MODEL)")
    ap.add_argument("--prompts", help="JSON list of {'text'}, {'chat': messages} or {'token_ids'} (default: built in)")
    ap.add_argument("--max-tokens", type=int, default=64, help="truncate each prompt to this many tokens")
    ap.add_argument("--long-prompt-tokens", type=int, default=640,
                    help="add one prompt of this many tokens (the repo's LICENSE) to cover the 512-token window; 0: no")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--reference", help="a JSON written by an earlier run: skip the reference step")
    ap.add_argument("--endpoint", help="vLLM base URL, e.g. http://localhost:8000: fetch prompt logprobs and compare")
    ap.add_argument("--served-model", help="model name at the endpoint (default: the first of /v1/models)")
    ap.add_argument("--out", required=True, help="JSON to write")
    args = ap.parse_args(argv)

    if args.reference:
        with open(args.reference) as f:
            data = json.load(f)
    else:
        import torch
        import transformers

        prompts = json.load(open(args.prompts)) if args.prompts else PROMPTS
        prompts = tokenize(args.model, prompts, args.max_tokens, args.long_prompt_tokens)
        t0 = time.time()
        positions = hf_reference(args.model, [p["token_ids"] for p in prompts], args.device, args.top_k)
        data = {"meta": {"model": os.path.realpath(args.model), "transformers": transformers.__version__,
                         "torch": torch.__version__, "device": args.device, "top_k": args.top_k,
                         "seconds": round(time.time() - t0, 1)},
                "prompts": [{**p, "reference": pos} for p, pos in zip(prompts, positions)]}
    errors = 0
    if args.endpoint:
        model = args.served_model or served_model(args.endpoint)
        top_k = data["meta"]["top_k"]
        for p in data["prompts"]:
            try:  # one failed request (e.g. a NaN logprob, which vLLM answers with HTTP 400) is that prompt's row
                raw = fetch_prompt_logprobs(args.endpoint, model, p["token_ids"], top_k)
                p["vllm"] = vllm_positions(raw, p["token_ids"], top_k)
            except (urllib.error.URLError, OSError, ValueError, RuntimeError) as e:
                p["vllm_error"] = request_error(e)
                errors += 1
                continue
            p["comparison"] = compare(p["reference"], p["vllm"])
        rows = [p["comparison"] for p in data["prompts"] if "comparison" in p]
        data["meta"].update({"endpoint": args.endpoint, "served_model": model})
        data["overall"] = overall(rows) if rows else None
        print(report(data["prompts"]))
    with open(args.out, "w") as f:
        json.dump(data, f)
    print(f"wrote {args.out}" + (f"; {errors} of {len(data['prompts'])} requests failed" if errors else ""))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
