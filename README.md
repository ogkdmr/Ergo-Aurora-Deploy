# Ergo-Aurora-Deploy

Run [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) (1.1T-parameter MoE, 55B active,
MXFP4) on a **single ALCF Aurora node** (12 Intel PVC tiles × 64 GB = 768 GB) with vLLM.

The vLLM on Aurora has no Ergo support. Upstream support ([vLLM PR #71117](https://github.com/vllm-project/vllm/pull/71117))
is NVIDIA-only. This repo provides an out-of-tree vLLM plugin that runs Ergo on Intel XPU.

**Status:** works end to end (offline generation, eager mode). It is not yet an OpenAI-compatible server, and it is not tuned. See [Roadmap](#roadmap).

## Results (one Aurora node, Dec 2026)

| Metric | Value |
|---|---|
| Layout | TP=4 × PP=3 (12 tiles), experts sharded 4-way (EP) inside each stage |
| Weights per tile (stage 0) | 47.6 GiB |
| KV cache per tile | 9.27 GiB → 411,665 tokens total (25× concurrency at 16K context) |
| Startup (load + profile) | 636 s (weight loading ≈ 418 s) |
| Decode, 1 request | 6.2 tok/s |
| Decode, 32 concurrent requests | 135 tok/s aggregate |
| MoE kernel vs. PyTorch reference | relative error ≈ 4e-3, cosine 0.99999 |

Outputs are coherent: the model reasons and then answers correctly. Examples: "84·3/2" → `126`; it writes a correct
iterative Fibonacci function with a docstring; asked who it is, it says "I'm Ergo, an AI assistant developed by Amazon."

## Why it fits, and why this layout

- **Memory:** the checkpoint is 626 GB. Routed experts are about 576 GB of MXFP4 (4.25 bits/param). The rest is about 50 GB:
  BF16 attention and shared experts, plus an FP32 embedding (8.6 GB) and a BF16 LM head.
  That leaves ~140 GB of the node's 768 GB for KV cache and activations.
- **TP=12 is impossible.** Ergo has 64 query heads and 8 KV heads, and neither divides by 12.
- **Data-parallel attention + EP=12 doesn't fit.** Each tile would need a full copy of the ~50 GB non-expert weights.
- **TP=4 × PP=3 works.** Each stage holds 21–22 layers. Within a stage, the 4 tiles split attention and the shared
  expert by TP, and each owns 64 of the 256 routed experts per layer.

## How the plugin works

Ergo architecture, from `config.json` and the upstream PR:
- 64 layers. Every 4th layer uses global causal attention with no positional encoding (NoPE). The others use interleaved RoPE with a 512-token sliding window.
- Per-head QK RMSNorm.
- Layer 0 is a dense ReLU² MLP. Layers 1–63 are MoE: 256 ReLU² experts, top-8 with sigmoid routing and a selection bias (DeepSeek-V3 style),
  routed scaling factor 2√2, and one shared expert.
- **Each routed expert's output is RMS-normalized with its own per-expert scale before the top-k sum.**
- Sublayer boundaries use post-norm plus a gated residual: `sigmoid(s)·branch + sqrt(1−sigmoid(s)²)·residual`.
  The residual stream stays in FP32.

| File | Purpose |
|---|---|
| `plugin/vllm_ergo_xpu/__init__.py` | Plugin entry point. Registers `ErgoConfig` with transformers/vLLM and `ErgoForCausalLM` with vLLM. |
| `plugin/vllm_ergo_xpu/config.py` | `ErgoConfig` (copied from the upstream PR). |
| `plugin/vllm_ergo_xpu/ops.py` | Plain-PyTorch FP32 versions of upstream's fused CUDA/Triton ops: RMSNorm, ReLU², interleaved RoPE, the residual-norm boundary. |
| `plugin/vllm_ergo_xpu/moe.py` | MoE on the XPU MXFP4 grouped-GEMM kernel (`vllm_xpu_kernels.XpuFusedMoe`), with the per-expert norm inserted before `moe_gather`. Also does manual EP and the routing. |
| `plugin/vllm_ergo_xpu/model.py` | Model and decoder layers, with pipeline-parallel support. Only the FP32 residual crosses stages. Includes a rank-local weight loader. |
| `plugin/vllm_ergo_xpu-0.1.dist-info/` | Entry-point metadata. Putting `plugin/` on `PYTHONPATH` is enough; no `pip install` needed. |

Key implementation details:
- **Per-expert norm hook.** The stock XPU kernel fuses the weighted top-k sum, so `ErgoXpuFusedMoe` replays its steps
  (remap → GEMM1 → ReLU² → GEMM2). It then normalizes the permuted GEMM2 rows, where each row's expert id is recovered
  from `cumsum(rows_per_expert)` without a host sync, and only then calls `moe_gather`. The checkpoint's expert layout
  (`[E, out, in/2]` uint8 FP4 + `[E, out, in/32]` E8M0 scales) is what the kernel expects, so no repacking is needed.
- **Expert parallelism.** Tile *r* of a stage owns experts `[64r, 64r+64)`. Every tile routes all tokens, computes its
  local routes, and the partial sums are all-reduced across the TP group.
- **Loader.** vLLM's default iterator would read all 626 GB on each of the 12 ranks. `load_weights` instead reads only
  that rank's layers, using `safe_open(...).get_slice` to pull just its 64 experts. Any parameter left unloaded is an error.
- **Deliberate numerical deviations from the reference:** expert activations are BF16, where the reference uses MXFP8;
  the router GEMM is FP32; logits are BF16 (the reference uses an FP32 head).

## Quickstart

```bash
git clone git@github.com:ogkdmr/Ergo-Aurora-Deploy.git && cd Ergo-Aurora-Deploy
# 1. Weights (login node). Override MODEL / HF_HOME in scripts/env.sh or the environment.
scripts/download.sh
# 2. Get a node. Compute nodes do not accept SSH from login nodes, so use an interactive job.
#    Wrapping it in screen keeps it alive if the terminal drops. ~5 min wait on debug.
screen -S ergo
qsub -I -l select=1:ncpus=64 -l walltime=1:00:00,filesystems=home:flare -A <project> -q debug
# 3. On the node: kernel check (1 tile, ~30 s; arg = EP rank 0-3), then the full model.
scripts/node.sh logs/moe.log tests/test_moe.py 0
scripts/node.sh logs/run.log scripts/run_ergo.py --max-tokens 1024 --batch 32
```

`scripts/node.sh` loads the `frameworks` module, puts `plugin/` on `PYTHONPATH`, and sets the Aurora networking variables
(`VLLM_HOST_IP` on the HSN interface, `CCL_PROCESS_LAUNCHER=None`). It writes all output to the given log, ending with
`### EXIT <code>`.

`scripts/run_ergo.py` options: `--tp 4 --pp 3 --max-model-len 16384 --max-tokens 1024 --batch N`. It uses `enforce_eager`,
`max_num_batched_tokens=2048`, `max_num_seqs=32`, `gpu_memory_utilization=0.95`, and the recommended sampling settings
(temperature 1.0, top_p 0.99).

### Prompt format

The chat format isn't ported yet, so vLLM runs with `skip_tokenizer_init=True`. `run_ergo.py` builds token IDs itself with
SentencePiece (`tokenizer.model`), matching `chat_template.jinja`:

```
System<ctrl0>{system}<ctrl100>\nUser<ctrl0>{user}<ctrl100>\nAssistant<ctrl0><ctrl1>
```

There is no BOS token. `<ctrl0>`=7 starts a turn, `<ctrl1>`/`<ctrl2>` (8/9) open and close reasoning, `<ctrl3>`/`<ctrl4>` (10/11)
wrap tool calls, and `<ctrl100>`=248 ends a turn. Stop on 248 and `<eos>`=1. These are SentencePiece CONTROL pieces, so text never
encodes to them; they must be inserted as IDs.

## Gotchas

- The `vllm_env` conda env under `FRAME-IDP/.../miniforge3/envs` is empty. Use `module load frameworks` (2026.1.0: vLLM
  0.26.1.dev, PyTorch 2.13 XPU).
- In non-interactive zsh, `module` isn't defined until `/etc/zsh.zshrc.local` is sourced; `scripts/env.sh` does this.
- vLLM logs `Loading weights took 531058 s`. The timer is wrong; trust `Model loading took … 418 s`.
- Startup takes about 10 minutes, so a 1-hour debug job leaves about 45 minutes of use.

## Roadmap

| Area | Issues |
|---|---|
| Throughput | [#1 Triton fused kernels](../../issues/1) · [#4 graph capture / torch.compile](../../issues/4) · [#11 speculative decoding (Ergo-dspark)](../../issues/11) · [#12 benchmark & profiling harness](../../issues/12) |
| Features | [#2 tokenizer, chat template, reasoning/tool parsers](../../issues/2) · [#3 FastAPI/uvicorn server](../../issues/3) |
| Fidelity | [#5 MXFP8 activations](../../issues/5) · [#6 accuracy validation](../../issues/6) · [#7 long-context validation](../../issues/7) |
| Ops | [#8 PBS jobs & multi-node](../../issues/8) · [#9 startup time](../../issues/9) · [#10 CPU tests & CI](../../issues/10) · [#13 upstream to vLLM](../../issues/13) |

## Credits and license

The model code is adapted from vLLM (Apache-2.0), PR #71117. This repository is Apache-2.0. Model weights are under the
[Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md).
