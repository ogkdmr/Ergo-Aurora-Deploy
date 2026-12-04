#!/usr/bin/env python
"""Replay logged generations through the plugin's math (ergo_mirror, BF16 as served) on the real checkpoint, one layer at
a time on CPU, and report:
- the first non-finite value (layer and op),
- the largest |activation| per op, against the overflow points (BF16 3.4e38; RMSNorm's FP32 x^2 at 1.8e19),
- our logprobs vs the server's for every generated token.

The input is a quality_probe.py run (branch quality-probes): each JSONL row has the generated `tokens`, their
`logprobs` and `top` lists, and `prompt_sha256`. The prompt ids are rebuilt from the prompts file with transformers'
chat template, and their sha256 must match. Needs transformers >= 5.26.0 (the ergo-ref venv over the frameworks module,
see test_hf_forward.py). Two ~220-token sequences take ~35 min and ~30 GB of RAM: 64 layers of 9.7 GB, read in
parallel one layer ahead, all 256 experts dequantized per layer.

    ERGO_TRITON=0 PYTHONPATH=plugin ~/.venvs/ergo-ref/bin/python tests/reference/replay_generation.py \\
        --run <quality.jsonl> --prompts <quality_prompts.jsonl> --ids code_rust,code_shell [--out replay.json]
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ergo_mirror  # noqa: E402
import tiny_ergo  # noqa: E402
from vllm_ergo_xpu.ops import rms_norm  # noqa: E402

DTYPE = torch.bfloat16
# A whole-byte LUT: the same values as ergo_mirror.deq_mxfp4 (checked at the first MoE layer), several times faster.
_LUT2 = torch.tensor([[ergo_mirror.FP4[b & 0xF], ergo_mirror.FP4[b >> 4]] for b in range(256)])


def fast_deq(q, s):
    out_dim, half_in = q.shape
    v = _LUT2[q.long()].view(out_dim, half_in * 2 // 32, 32)
    return (v * torch.exp2(s.float() - 127)[..., None]).view(out_dim, half_in * 2)


class Recorder:
    """Largest |x| per (layer, op) and the first non-finite one, fed by wrappers around the replay's functions."""

    def __init__(self):
        self.stats, self.first_bad, self.tags, self.layer = {}, None, ["?"], 0

    def note(self, name, t):
        t = t.float()
        key = (self.layer, name)
        self.stats[key] = max(self.stats.get(key, 0.0), float(t.abs().max()) if t.numel() else 0.0)
        if self.first_bad is None and not bool(torch.isfinite(t).all()):
            self.first_bad = key

    @contextlib.contextmanager
    def op(self, name):
        self.tags.append(name)
        try:
            yield
        finally:
            self.tags.pop()

    @contextlib.contextmanager
    def installed(self):
        """Note every replay GEMM output under the op that issued it, and dequantize with fast_deq; undone on exit."""
        saved = {"linear": ergo_mirror.linear, "deq_mxfp4": ergo_mirror.deq_mxfp4}
        methods = {m: getattr(ergo_mirror.ErgoMirror, m) for m in ("attention", "mlp", "experts", "moe")}
        names = {"attention": "attn qkv/wo", "mlp": "dense up/down", "experts": "expert up/down",
                 "moe": "shared up/down"}

        def recorded_linear(x, w):
            y = saved["linear"](x, w)
            self.note(self.tags[-1], y)
            return y

        def tagged(meth):
            def call(mirror, *a, **k):
                with self.op(names[meth]):
                    return methods[meth](mirror, *a, **k)
            return call

        ergo_mirror.linear = recorded_linear
        for meth in methods:
            setattr(ergo_mirror.ErgoMirror, meth, tagged(meth))
        try:
            yield
        finally:
            ergo_mirror.linear, ergo_mirror.deq_mxfp4 = saved["linear"], saved["deq_mxfp4"]
            for meth, orig in methods.items():
                setattr(ergo_mirror.ErgoMirror, meth, orig)


def load_hrl():
    spec = importlib.util.spec_from_file_location("hrl", HERE.parents[1] / "scripts" / "hf_reference_logits.py")
    hrl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hrl)
    return hrl


def sequences(model, run, prompts, ids):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    P = {r["id"]: r for r in map(json.loads, open(prompts))}
    R = {r.get("id"): r for r in map(json.loads, open(run))}
    out = {}
    for pid in ids:
        row = R[pid]
        prompt = tok.apply_chat_template(P[pid]["messages"], add_generation_prompt=True, tokenize=True,
                                         enable_thinking=False)
        prompt = list(prompt["input_ids"] if hasattr(prompt, "keys") else prompt)
        sha = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()  # as quality_probe.py
        if sha != row["prompt_sha256"]:
            raise SystemExit(f"{pid}: rebuilt prompt ids do not match the run's prompt_sha256")
        out[pid] = (prompt, row["tokens"], row["logprobs"], row["top"])
    return out


def mirror_skeleton(cfg):
    """An ErgoMirror without weights; replay() gives it one layer's parameters at a time."""
    m = ergo_mirror.ErgoMirror.__new__(ergo_mirror.ErgoMirror)
    m.config, m.dtype, m.eps, m.L = cfg, DTYPE, cfg.rms_norm_eps, cfg.num_hidden_layers
    m.nh, m.nkv, m.D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    m.q_size, m.kv_size = m.nh * m.D, m.nkv * m.D
    m.rope = ergo_mirror.InterleavedRope(m.D, cfg.rope_theta, 1 << 15)
    m.top_k, m.scaling, m.routes = cfg.num_experts_per_tok, cfg.moe_routed_scaling_factor or 1.0, {}
    return m


def layer_params(cfg, tensors):
    """ergo_mirror.load_params's rules, applied to one layer's tensors."""
    out = {}
    for name, w in tensors.items():
        _, idx, rest = name.split(".", 2)
        pre = f"model.layers.{idx}."
        if rest in ergo_mirror.LAYER_MAP:
            out[pre + ergo_mirror.LAYER_MAP[rest]] = w.float()
        elif rest.startswith("feed_forward.") and cfg.is_moe_layer(int(idx)):
            attr, value = ergo_mirror._moe_ckpt_weight(rest[len("feed_forward."):], w, DTYPE)
            out[pre + "feed_forward." + attr] = value
        else:
            out[pre + rest] = w.to(DTYPE)
    return out


def replay(model, seqs, log=print):
    hrl = load_hrl()
    cfg = ergo_mirror.load_config(model)
    rec = Recorder()
    with rec.installed():
        return _replay(model, seqs, hrl, cfg, rec, log)


def _replay(model, seqs, hrl, cfg, rec, log):
    mirror = mirror_skeleton(cfg)
    ckpt = hrl.Checkpoint(model)
    norms = ckpt.tensors([f"layers.{i}.attention_norm.weight" for i in range(cfg.num_hidden_layers)] + ["norm.weight"])
    state = {}
    for pid, (prompt, gen, _, _) in seqs.items():
        seq = prompt + gen[:-1]  # the last generated token is never an input
        rows = ckpt.rows("tok_embeddings.weight", seq)
        residual = torch.stack([rows[t] for t in seq]).float()
        state[pid] = (torch.arange(len(seq)), residual,
                      rms_norm(residual, norms["layers.0.attention_norm.weight"], cfg.rms_norm_eps).to(DTYPE))
    t0 = time.time()
    for i in range(cfg.num_hidden_layers):
        rec.layer, t = i, time.time()
        mirror.p = layer_params(cfg, ckpt.layer(i, prefetch=i + 1 if i + 1 < cfg.num_hidden_layers else None))
        if cfg.is_moe_layer(i) and ergo_mirror.deq_mxfp4 is not fast_deq:
            q, s = (mirror.p[f"model.layers.{i}.feed_forward.{n}"][5] for n in ("w13", "w13_scale"))
            assert torch.equal(fast_deq(q, s).view(torch.int32), ergo_mirror.deq_mxfp4(q, s).view(torch.int32))
            ergo_mirror.deq_mxfp4 = fast_deq
        nxt = norms[f"layers.{i + 1}.attention_norm.weight" if i + 1 < cfg.num_hidden_layers else "norm.weight"]
        with torch.no_grad(), ergo_mirror.shared_add_rounding(DTYPE):
            for pid, (pos, residual, hidden) in state.items():
                residual, hidden = mirror.layer(i, pos, residual, hidden, nxt)
                rec.note("residual (FP32)", residual)
                rec.note("next input (BF16)", hidden)
                state[pid] = (pos, residual, hidden)
        mirror.p = None
        peak = max(v for (layer, _), v in rec.stats.items() if layer == i)
        log(f"layer {i:2d}: {time.time() - t:5.1f} s, max|activation| {peak:.3g}"
            + (f", FIRST NON-FINITE {rec.first_bad}" if rec.first_bad else ""))
    head = ckpt.tensors(["output.weight"])["output.weight"]
    ckpt.close()
    results = {}
    for pid, (prompt, gen, server_lp, server_top) in seqs.items():
        logprobs = torch.log_softmax(ergo_mirror.linear(state[pid][2], head).float(), -1)[len(prompt) - 1:]
        ours = logprobs.gather(1, torch.tensor(gen)[:, None])[:, 0]
        d = (ours - torch.tensor(server_lp)).abs()
        top1 = (logprobs.argmax(-1) == torch.tensor([t[0][0] for t in server_top])).float().mean().item()
        results[pid] = {"positions": len(gen), "finite": bool(torch.isfinite(logprobs).all()), "top1_agree": top1,
                        "dlogprob_mean": d.mean().item(), "dlogprob_max": d.max().item(), "argmax_at": int(d.argmax()),
                        "per_position": [{"token": t, "ours": o, "server": v, "ours_top": [[i, x] for x, i in zip(
                            *[u.tolist() for u in logprobs[j].topk(5)])], "server_top": server_top[j]}
                            for j, (t, o, v) in enumerate(zip(gen, ours.tolist(), server_lp))]}
    by_op = {}
    for (layer, name), v in rec.stats.items():
        if v > by_op.get(name, (0.0, -1))[0]:
            by_op[name] = (v, layer)
    return {"first_non_finite": rec.first_bad, "max_by_op": by_op, "results": results,
            "seconds": round(time.time() - t0)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=tiny_ergo.MODEL)
    ap.add_argument("--run", required=True, help="a quality_probe.py JSONL")
    ap.add_argument("--prompts", required=True, help="the prompts JSONL it ran")
    ap.add_argument("--ids", required=True, help="comma-separated prompt ids")
    ap.add_argument("--out", help="JSON with every position: our and the server's logprob and top-5")
    args = ap.parse_args(argv)
    out = replay(args.model, sequences(args.model, args.run, args.prompts, args.ids.split(",")))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f)
    for pid, r in out["results"].items():
        print(f"{pid}: {r['positions']} generated positions, finite {r['finite']}, top-1 agreement "
              f"{r['top1_agree']:.3f}, |dlogprob| of the server's tokens mean {r['dlogprob_mean']:.4f} max "
              f"{r['dlogprob_max']:.4f} at {r['argmax_at']}")
    print("largest |activation| per op:")
    for name, (v, layer) in sorted(out["max_by_op"].items()):
        print(f"  {name:<20} {v:.4g} (layer {layer})")
    print(f"first non-finite: {out['first_non_finite'] or 'none'}; {out['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
