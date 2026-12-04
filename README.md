# Ergo-Aurora-Deploy

Run [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) (1.1T-parameter MoE, 55B active,
MXFP4) on a **single ALCF Aurora node** (12 Intel PVC tiles × 64 GB = 768 GB) with vLLM.

The vLLM on Aurora has no Ergo support. Upstream support ([vLLM PR #71117](https://github.com/vllm-project/vllm/pull/71117))
is NVIDIA-only. This repo provides an out-of-tree vLLM plugin that runs Ergo on Intel XPU.

**Status:** works end to end, offline and as an OpenAI/Anthropic-compatible `vllm serve` endpoint for coding agents (see [Serving agents](#serving-agents-vllm-serve)), with fused Triton kernels. See [Performance](#performance) and [Roadmap](#roadmap).

## Results (one Aurora node, Dec 2026)

| Metric | Value |
|---|---|
| Layout | TP=4 × PP=3 (12 tiles), experts sharded 4-way (EP) inside each stage |
| Weights per tile (stage 0) | 47.6 GiB |
| KV cache per tile | 9.27 GiB → 411,665 tokens total (25× concurrency at 16K context) |
| Startup (load + profile) | 520–640 s cold; ≈150–190 s when the weights are already in the node's page cache |
| Decode, 1 request | 11.1 tok/s (90 ms/token) with the Triton kernels, ≈15 tok/s (65 ms) with decode graphs; 6.2 tok/s with the torch reference path |
| Decode, 32 concurrent requests | 163 tok/s aggregate (Triton); 120 tok/s (torch) |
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
| `plugin/vllm_ergo_xpu/__init__.py` | Plugin entry point. Registers `ErgoConfig` with transformers/vLLM and `ErgoForCausalLM` with vLLM. Holds `__version__` and the supported vLLM range (`SUPPORTED_VLLM`); logs both at registration. |
| `plugin/vllm_ergo_xpu/config.py` | `ErgoConfig` (copied from the upstream PR). |
| `plugin/vllm_ergo_xpu/ops.py` | Plain-PyTorch FP32 reference versions of upstream's fused CUDA/Triton ops: RMSNorm, ReLU², interleaved RoPE, the residual-norm boundary. Also the `ERGO_TRITON` switch and the `ERGO_PROFILE_SCOPES` profiler ranges. |
| `plugin/vllm_ergo_xpu/triton_ops.py` | Fused Triton kernels (used by default): residual-norm boundary, QK-norm + RoPE, per-expert norm + top-k gather, router. |
| `plugin/vllm_ergo_xpu/moe.py` | MoE on the XPU MXFP4 grouped-GEMM kernel (`vllm_xpu_kernels.XpuFusedMoe`), with the per-expert norm inserted before `moe_gather`. Also does manual EP and the routing. |
| `plugin/vllm_ergo_xpu/model.py` | Model and decoder layers, with pipeline-parallel support. Only the FP32 residual crosses stages. Includes a rank-local weight loader. |
| `plugin/vllm_ergo_xpu/nan_check.py` | `ERGO_NAN_CHECK=1`: a finiteness check at every stage of every layer, which reports where a forward pass first goes non-finite (off by default, and then free). See [NaN hunt](#nan-hunt-20). |
| `plugin/vllm_ergo_xpu/tokenizer.py`, `renderer.py`, `parser.py` | Chat support, all registered as `ergo`: SentencePiece `ErgoTokenizer`; chat renderer (messages → token IDs, matching `chat_template.jinja`); reasoning and tool-call parsers on vLLM's parser engine. |
| `plugin/vllm_ergo_xpu-0.2.0.dist-info/` | Hand-written entry-point metadata, so that `plugin/` on `PYTHONPATH` works without `pip install` (see [Install the plugin](#install-the-plugin)). |
| `pyproject.toml` | The `vllm-ergo-xpu` package: entry point, version from `__version__`, no dependencies. Also the ruff config. |
| `tests/` | CPU tests (ops, config, packaging, probes, chat) and XPU tests (Triton kernels, MoE). `.github/workflows/ci.yml` runs ruff and the CPU tests that need no vLLM. |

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

## Performance

All numbers are from one Aurora node at TP=4 × PP=3, eager mode, BF16 activations, with synthetic 128-token prompts,
greedy decoding and 128 new tokens (`scripts/bench.py`, job 9157644). ITL is inter-token latency.

| Variant | B=1 ITL | B=1 tok/s | B=8 tok/s | B=32 tok/s | TTFT 2K / 8K prompt |
|---|---|---|---|---|---|
| torch reference (`ERGO_TRITON=0`) | 161.5 ms | 6.2 | 41.2 | 120.0 | 2.44 / 3.83 s |
| **Triton kernels (default)** | **90.4 ms** | **11.1** | **67.5** | **163.4** | **1.63 / 2.49 s** |
| speedup | 1.79× | | 1.64× | 1.36× | 1.50 / 1.54× |

End-to-end check at this commit with defaults (`scripts/run_ergo.py`, job 9157850): 29/29 tests pass, outputs are
coherent, single-stream decode runs at 11.7 tok/s (6.2 before), and the 32-request batch at 181.5 tok/s (134.7 before).

**What the kernels fuse** (`plugin/vllm_ergo_xpu/triton_ops.py`). Each one replaces a chain of 10–20 eager ops:

| Kernel | Replaces | Calls per token |
|---|---|---|
| `residual_norm` | shared-expert RMSNorm + add, post-norm, gated residual `σ(s)·b + √(1−σ(s)²)·r`, next-layer input norm | 128 |
| `qk_norm_rope` | per-head Q/K RMSNorm, interleaved RoPE (FP32), BF16 cast; writes contiguous q/k | 64 |
| `expert_norm_gather` | `searchsorted` expert-id recovery, per-expert-scale gather, RMSNorm, BF16 rounding, `moe_gather`; also drops the GEMM2 zero-fill | 63 |
| `route` | sigmoid, selection bias, top-8, renormalize, ×2√2 (the gate weight is cast to FP32 once instead of on every call) | 63 |

The kernels keep the reference's FP32 math and BF16 rounding points. `tests/test_triton_ops.py` checks each one against the
torch op it replaces. Greedy outputs stay coherent but are not bit-identical: reduction order differs, so greedy argmax
can flip after a few tokens.

**Where the time goes now.** On rank 0 over a 16-token profiled decode window, the kernel count dropped from 45,280 to
10,764, and the Triton kernels total ≈26 ms of device time. About 85% of device time is `oneccl_invoke_barrier`: ranks
waiting on each other inside the 3 TP all-reduces per layer and the PP hand-offs. The MXFP4 grouped GEMMs are ≈3%. The
remaining cost is host-side launch overhead in eager mode, made worse by synchronization across 12 ranks. That makes
graph capture / `torch.compile` ([#4](../../issues/4)) the next lever, rather than more kernel fusion.

**Tried and rejected** (measured in the same job; the code was removed):
- *Single all-reduce per MoE layer* (shared-expert and routed partial sums stacked into one call): no gain within noise
  (B=1 92.1 ms, B=32 166 tok/s). Per-call collective latency is not the bottleneck.
- *TP=2 × PP=6* (TP all-reduces inside one GPU's two tiles): worse (B=1 95.0 ms, B=32 103.6 tok/s). More pipeline stages
  hurt batched decode more than the cheaper intra-GPU all-reduce helps. Reproduce with variant `triton_tp2`.

### Decode graphs (XPU graph capture, #4)

vLLM can record each decode step as one XPU graph and replay it, which removes per-kernel launch overhead. It works with
this plugin: the Triton kernels, the MXFP4 grouped GEMMs and the oneCCL all-reduces all capture and replay correctly.
It stays opt-in (`bench.py --graph-sizes 1,2,4,8,16,32`):

```bash
export VLLM_XPU_ENABLE_XPU_GRAPH=1      # off by default in this vLLM build
# LLM(..., enforce_eager=False, compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
#                                                  "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32]})
# vllm serve: drop --enforce-eager and pass the same dict via --compilation-config '{...}'
```

Measured on one node, same job for each comparison (jobs 9158151 and 9158333):

| | B=1 ITL | B=8 tok/s | B=32 tok/s | Extra startup | Graph memory/tile |
|---|---|---|---|---|---|
| eager (Triton) | 82.5 / 99.9 ms | 67.9 / 62.1 | 162.5 / 163.1 | — | — |
| **graphs, sizes 1–32** | **65.4 / 64.6 ms** | 67.0 / 66.5 | 155.7 / 153.0 | ≈ +1 min | 0.29 GiB |
| graphs, sizes 1–8 | — / 64.9 ms | — / 64.5 | — / 118.5 | | 0.11 GiB |

- Graphs cut batch-1 inter-token latency by 1.26–1.55×. They are about even at batch 8 and 4–6% slower at batch 32.
  With few active sequences per endpoint, which is typical when most agents are waiting on tools, they help. For pure
  high-batch throughput, eager is marginally better.
- Capturing only small batch sizes (1–8) made batch 32 much slower (118 vs. 163 tok/s), even though batches above the
  largest captured size should fall back to eager. The cause is unknown, so capture every size up to `max_num_seqs`.
- `FULL_DECODE_ONLY` needs no `torch.compile` (compilation mode 0, `TORCH_COMPILE_DISABLE=1`); prefill runs eagerly.
  Piecewise graphs would need `@support_torch_compile` on the model, which hasn't been tried.
- Batch-1 eager latency varies between nodes (82–100 ms), so compare variants within one job.

**Determinism.** Greedy outputs are not bit-reproducible, even run-to-run in eager mode: three eager runs of the same
code diverged at tokens 9, 9 and 28, likely from all-reduce ordering. Graph runs diverge from eager runs similarly. All
outputs were coherent and on-task. A logprob-level comparison is tracked in #6.

### Reproducing

```bash
# Unattended (no interactive shell needed): pytest, then each variant on the same node.
# The first variant pays the cold weight load; later ones hit the page cache.
qsub -A <project> -v VARIANTS="torch triton",PROFILE=0,TESTS=1 scripts/pbs_bench.sh   # -> logs/bench/<jobid>/
# With a torch-profiler window per variant (adds ERGO_PROFILE_SCOPES=1 ranges), then summarize one rank:
qsub -A <project> -v VARIANTS=triton,PROFILE=1 scripts/pbs_bench.sh
# Eager vs. decode graphs (variants: torch, triton, triton_tp2, graph, graph_small):
qsub -A <project> -v VARIANTS="triton graph" scripts/pbs_bench.sh
python scripts/profile_summary.py logs/bench/<jobid>/profile_triton/dp0_pp0_tp0_*.pt.trace.json.gz
# Any entry point as a batch job:
qsub -A <project> -v CMD="scripts/run_ergo.py --max-tokens 1024",TESTS=1 scripts/pbs_run.sh   # -> logs/run/<jobid>/
```

`bench.py` writes JSON with the git SHA, the `ERGO_*` env vars, startup time, decode/prefill rows and a 64-token greedy
fingerprint. Debug-queue limits: one running and one queued job per user.

## Quickstart

```bash
git clone git@github.com:ogkdmr/Ergo-Aurora-Deploy.git && cd Ergo-Aurora-Deploy
# 1. Weights (login node). Override MODEL / HF_HOME in scripts/env.sh or the environment.
scripts/download.sh
#    CPU tests, also on the login node (~20 s; the XPU tests skip):
zsh -c 'source scripts/env.sh; rehash; PYTHONPATH=plugin python -m pytest -q tests'
# 2. Get a node. Compute nodes do not accept SSH from login nodes, so use an interactive job.
#    Wrapping it in screen keeps it alive if the terminal drops. ~5 min wait on debug.
screen -S ergo
qsub -I -l select=1:ncpus=64 -l walltime=1:00:00,filesystems=home:flare -A <project> -q debug
# 3. On the node: unit tests (1 tile), then the full model.
#    (Or skip the interactive job and use scripts/pbs_run.sh; see Performance.)
scripts/node.sh logs/tests.log -m pytest -q tests      # ~1 min: Triton kernels + MoE on all 4 EP ranks
scripts/node.sh logs/run.log scripts/run_ergo.py --max-tokens 1024 --batch 32
```

`scripts/node.sh` loads the `frameworks` module, puts `plugin/` on `PYTHONPATH`, and sets the Aurora networking variables
(`VLLM_HOST_IP` on the HSN interface, `CCL_PROCESS_LAUNCHER=None`). It writes all output to the given log, ending with
`### EXIT <code>`.

`scripts/run_ergo.py` options: `--tp 4 --pp 3 --max-model-len 16384 --max-tokens 1024 --batch N`. It uses `enforce_eager`,
`max_num_batched_tokens=2048`, `max_num_seqs=32`, `gpu_memory_utilization=0.95`, and the recommended sampling settings
(temperature 1.0, top_p 0.99).

### Prompt format

The default `run_ergo.py` path runs vLLM with `skip_tokenizer_init=True` and builds token IDs itself with SentencePiece
(`tokenizer.model`), matching `chat_template.jinja`. The chat path below and `vllm serve` do this through the plugin's
renderer instead:

```
System<ctrl0>{system}<ctrl100>\nUser<ctrl0>{user}<ctrl100>\nAssistant<ctrl0><ctrl1>
```

There is no BOS token. `<ctrl0>`=7 starts a turn, `<ctrl1>`/`<ctrl2>` (8/9) open and close reasoning, `<ctrl3>`/`<ctrl4>` (10/11)
wrap tool calls, and `<ctrl100>`=248 ends a turn. Stop on 248 and `<eos>`=1. These are SentencePiece CONTROL pieces, so text never
encodes to them; they must be inserted as IDs.

### Chat path (opt-in, `--chat`)

The plugin also registers, under the name `ergo`, a SentencePiece `ErgoTokenizer`, a chat renderer that encodes messages
straight to the token IDs above (default system prompt, `enable_thinking=False`, tools, reasoning and tool-call history,
tool results in call order), and reasoning / tool-call parsers (`--reasoning-parser ergo --tool-call-parser ergo`).
`tokenizer_mode` switches to `ergo` automatically for `ErgoForCausalLM`, so `LLM.chat` works without `skip_tokenizer_init`.
`scripts/run_ergo.py --chat [--no-thinking]` uses it; pass `SamplingParams(skip_special_tokens=False)` so the parser sees the
CONTROL pieces. Not ported from the upstream PR: xgrammar structural tags (forced `tool_choice`), strict-thinking logits
processor, structured outputs with this tokenizer. History tool-call arguments given as strings are re-serialized compactly
(as upstream does), where `chat_template.jinja` pastes them verbatim. CPU tests: `tests/chat/`.

## Install the plugin

The plugin is a Python package, `vllm-ergo-xpu`. vLLM finds it through the entry point
`vllm.general_plugins: ergo_xpu = vllm_ergo_xpu:register` and calls `register()` in every process, so nothing has to
import it by hand. It declares no dependencies: the target env must already have **vLLM 0.26.x (XPU build)**, PyTorch XPU,
triton-xpu, transformers and sentencepiece, as ALCF's `frameworks/2026.1.0` does, and `--no-deps` keeps pip from
touching them. At registration the plugin logs `vllm-ergo-xpu <version> registered ... (vLLM <version>)`. It warns
when vLLM is outside `SUPPORTED_VLLM` (`==0.26.*`), because it uses internal vLLM APIs.

**Into an env.** The frameworks module is read-only, so install into an env built on it, or into the env a launcher
stages. `--no-build-isolation` builds with that env's own setuptools, which must be version 77 or newer (the frameworks
module has 79). Without the flag, pip downloads a suitable one, which needs network access.

```bash
source scripts/env.sh                                          # zsh: module load frameworks
python -m venv --system-site-packages ~/.venvs/ergo-plugin     # sees the module's vLLM, torch, triton
~/.venvs/ergo-plugin/bin/python -m pip install --no-deps --no-build-isolation .
~/.venvs/ergo-plugin/bin/python scripts/check_plugin.py --installed   # preflight: OK, or what is wrong
```

`scripts/check_plugin.py` runs vLLM's own plugin loader. It fails unless Ergo's model, tokenizer, renderer and parsers
get registered on a supported vLLM. `--installed` also requires the plugin and its entry point to come from that env's
own site-packages, not from a checkout, a symlink or `.pth` file pointing at one, or a copy in the module's env.

Serve with that env's python: `ERGO_PYTHON=~/.venvs/ergo-plugin/bin/python scripts/serve_ergo.sh` runs
`<python> -m vllm.entrypoints.cli.main serve`, keeps this checkout off `PYTHONPATH`, and refuses to start if the
preflight fails. `scripts/node.sh` also runs `ERGO_PYTHON`. `pbs_serve_probe.sh`'s `installed` variant serves from
`ERGO_VENV`, which defaults to `~/.venvs/ergo-plugin`. Plain `vllm` on `PATH` is the module's script, pinned to the
module's python, so it never sees the venv. Run pip without `PYTHONPATH=plugin`: with it, pip mistakes the checkout for
the installed copy and does not remove the old version. A build leaves `build/` and `plugin/vllm_ergo_xpu.egg-info/`
behind (gitignored, safe to delete).

**From a checkout.** `scripts/node_env.sh`, which `scripts/node.sh` and `scripts/serve_ergo.sh` source, puts `plugin/`
on `PYTHONPATH`; no install is needed. vLLM discovers plugins by entry point, not by import path, so
`plugin/vllm_ergo_xpu-0.2.0.dist-info/` carries one: a hand-written copy of the metadata pip generates, which a test
keeps in step with `pyproject.toml`. If the package is installed as well, the checkout wins: Python imports `plugin/`
first and vLLM sees a single `ergo_xpu` entry point, so `register()` runs once per process (it is idempotent anyway).

**Aegis and ExaForge.** Aegis stages a conda-pack env to node-local `/tmp` by MPI broadcast and runs every instance with
`PYTHONNOUSERSITE=1`. Install the plugin into that env before packing it, so the staged env is self-contained, and drop
`PYTHONPATH` from the model's `env` (`configs/ergo.yaml` points it at a checkout today):

```bash
<env>/bin/python -m pip install --no-deps --no-build-isolation <this checkout>   # then conda pack the env
```

With `frameworks_module`, where Aegis stages no env and its instances run the module's `vllm`, keep `PYTHONPATH`,
preferably on a fixed snapshot instead of a live checkout: `pip install --no-deps --no-build-isolation --target <dir> .`
writes the package and its metadata to `<dir>`. In either case, run `scripts/check_plugin.py` with the instance's python
as a preflight, adding `--installed` for a staged env. ExaForge launches Ergo through Aegis configs, so it follows
whichever the config uses.

## Serving agents (`vllm serve`)

One node serves Ergo through vLLM's own OpenAI- and Anthropic-compatible server, so an endpoint can be the `BASE_URL`
of a coding agent:

```bash
scripts/serve_ergo.sh            # on a compute node: TP=4 x PP=3, served model name "ergo", port 8000
#   env: PORT, ERGO_MAX_MODEL_LEN (65536), ERGO_MAX_NUM_SEQS (64), ERGO_GRAPHS=1 (see the warning below),
#   ERGO_PYTHON (serve a pip-installed plugin, see Install the plugin);
#   extra args go to `vllm serve`, e.g. --kv-cache-dtype fp8
# from other nodes: http://<host>.hsn.cm.aurora.alcf.anl.gov:8000 (set no_proxy for *.hsn.cm.aurora.alcf.anl.gov)
```

It runs `--enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo`. Answers come back in `content` and
Ergo's reasoning in `reasoning_content`. To turn thinking off, send `chat_template_kwargs: {"enable_thinking": false}`.
A turn that never closes its reasoning block, and ends with its end token, answers with that text: Ergo sometimes
writes its answer without the (empty) reasoning block, which left Codex with "no last agent message" (#20; 5 of 356
Codex answer turns in job 9160006, each the answer itself). A turn cut by `max_tokens` stays reasoning (a thought is
no answer), and so does every turn of a request with `include_reasoning: false`. Non-streaming responses, and `/v1/responses`' `response.completed`, move the text
from `reasoning_content` to `content`; a stream has already sent it as reasoning, so it sends it again as content at
the end. A turn whose reasoning holds a call's `<ctrl3>`/`<ctrl4>` stays reasoning, so that the call's JSON never
becomes the answer. `ERGO_PARSER_PROMOTE_REASONING=0` keeps every such turn reasoning only, as upstream vLLM's parsers
do. `ERGO_PARSER_RECOVER=1` (off by default) parses a call the model opens while still reasoning, toy-027's
`<ctrl3>{"name":...,"arguments":<ctrl2>{...}}<ctrl4>`: the `<ctrl3>` ends reasoning and opens the call, and control
tokens inside a call body are dropped. No output of job 9160006 had that shape (0 of 2,137).
Startup takes about 9.5 min cold and 2.5–4 min warm; `/health` reports readiness.

**Compatibility, verified on a node** (jobs 9158521, 9158615, 9158755; `scripts/probe_api.py`, ExaForge `vllm_probe.py smoke`):

| Route | Protocol | Checks that pass | Harness tried |
|---|---|---|---|
| `/v1/chat/completions` | OpenAI Chat Completions | answer/reasoning split, thinking off, tool call, multi-turn tool loop, streaming | **OpenClaude**: completed a Bash tool task (Hermes and Pi speak this protocol; their CLIs are not tested yet) |
| `/v1/responses` | OpenAI Responses | text, `function_call` | Codex CLI not installed yet (ExaForge #20) |
| `/v1/messages` | Anthropic Messages | thinking + text blocks, `tool_use`, SSE stream | **Claude Code** (`ANTHROPIC_BASE_URL`): completed a Bash tool task, in eager mode |

**Known limits.** `tool_choice: "required"`, a named tool choice, and structured outputs need xgrammar, which can't use
this SentencePiece tokenizer in vLLM 0.26; `"auto"` works. **Don't use `ERGO_GRAPHS=1` for agents:** under decode graphs, **two concurrent 22K-token requests hang the engine**
(`RPC call to sample_tokens timed out`, job 9159394). The same load runs fine eagerly, and a single 22K request under
graphs also works. This is the agent workload, and graphs help least there, so serve eagerly (the default) (#4).

**Capacity and load** (one node, eager, 3000-token shared-prefix prompts, ExaForge `vllm_probe.py bench`):

| Concurrent requests | 1 | 8 | 32 | 64 |
|---|---|---|---|---|
| Aggregate tok/s | 10.8 | 69.5 | 182 | 297 |
| Per-request tok/s | 10.8 | 9.0 | 5.9 | 4.8 |

Prefix-cache hit rate was 97% with 0 preemptions. **KV capacity** (`scripts/kv_probe.py`, job 9159060): 16 distinct
60K-token contexts held resident at once (all running, 0 preemptions) use **75.8%** of the node's KV pool in BF16 and
**38.2%** with `--kv-cache-dtype fp8`. That puts the pool at about **21** such contexts per node in BF16 (≈10 at 128K) and
**41** with FP8 KV (≈20 at 128K). The effective cost is ≈110 KiB/token in BF16, a bit under twice the theoretical
64 KiB (16 global layers), so the hybrid allocator frees most, but not all, sliding-window blocks (#7). FP8 KV passed
every probe check; its quality beyond that is untested (#6, #17).
**Two-node endpoints (#16):** one Ergo endpoint over 2 nodes (TP=4 × PP=6, 24 tiles, launched by Aegis's
`configs/ergo_2node.yaml`, job 9159396) holds the same 16 × 60K contexts in **8.9%** of its pool. That's about 179 such contexts
per endpoint, ≈90 per node, **≈4.3× the long-context density of a 1-node endpoint**; vLLM reports 67.9 concurrent 128K requests.
All probes pass, and it was ready 100 s after staging. For long-horizon agents, prefer 2-node endpoints.
Prefill runs at about 3.3K tokens/s, so re-prefilling an evicted 60K context costs about 18 s.

**Tool-call probe (#20).** `scripts/toolcall_probe.py` measures how often Ergo's control tokens come out malformed
in agent turns, and what the `ergo` parsers make of them:

```bash
# on a node, against a server (frameworks python: source scripts/env.sh): raw outputs, control tokens kept
python3 scripts/toolcall_probe.py run http://localhost:8000 --n 500 --parallel 64 --time-budget 720 --out raw.jsonl
# anywhere with the frameworks module: classify, replay through the parsers as the server does, report
PYTHONPATH=plugin python scripts/toolcall_probe.py classify raw.jsonl --json report.json
```

- **Request set.** `run` samples `scripts/data/toolcall_requests.jsonl`, with each harness's turn 1 (a call is
  expected) and the turn after one tool result. The harnesses are OpenClaude (chat completions), Codex (Responses)
  and Claude Code (Messages). The requests are the ones the CLIs sent through `exaforge swarm run` to a recording
  mock, converted with vLLM's own Responses and Messages code, and they render to the very prompts of the failed
  swarm tasks (3170 tokens for toy-027, 3310 for toy-005).
- **Sampling.** None of the harnesses sends temperature or top_p, so the server applies `generation_config.json`:
  1.0 and 0.99. `run` samples at those by default.
- **Output.** `classify` puts each output in a class from its token ids (a call, `<ctrl3>` before `<ctrl2>`, no
  `<ctrl2>`, no `<ctrl3>` or `<ctrl4>`, bad JSON, several calls, plain content, truncated, other). It replays
  each output through the `DelegatingParser` that `--reasoning-parser ergo --tool-call-parser ergo` builds:
  streamed one token per delta, in merged deltas, and non-streaming. It then reports, per class and per request,
  what an agent received.
- **Node run:** `qsub -A <project> -v VARIANTS=toolcall,TESTS=0,AGENTS=0 scripts/pbs_serve_probe.sh` should take
  about 25 min: a 9–10 min cold start, at most 12 min of capture (up to 500 outputs per request), classification
  and the stop. The results go to `toolcall_classes.txt` and `toolcall_report.json`.
- **Status:** job 9160006 sampled 2,137 outputs, about 356 per request. Calls (1,007) and answers (1,123) parsed
  on every path. The losses were the malformed outputs:
  - 5 turns that never closed reasoning, 1.4% of Codex's answer turns. They now answer with that text (see Serving
    agents).
  - one call without `<ctrl3>` and without its name;
  - one call whose body is missing a quote.
  - No output had toy-027's shape. On CPU the replay turns toy-027's 31-token output into exactly the answer
    OpenClaude got; with `ERGO_PARSER_RECOVER=1` it becomes its call.

  The parser bugs the probe found are fixed and tested in `tests/chat/`: `test_toolcall_classify.py`,
  `test_parser_splits.py` (any split into deltas parses as one token per delta, and as non-streaming) and
  `test_parser_golden.py` (well-formed turns parse as before).

**Validate a deployment unattended:**
`qsub -A <project> -v VARIANTS="eager fp8kv",TESTS=1,AGENTS=1,ERGO_MAX_MODEL_LEN=131072 scripts/pbs_serve_probe.sh`
runs pytest on GPU, then for each server variant the API probe, ExaForge's smoke test, the headless agents (first
variant only), the load test and the KV probe. Results go to `logs/serve/<jobid>/`, with `summary.txt` first. The job
exits 1 if the tests failed, a server died or stopped answering during any step, or a probe (API, smoke, bench, KV)
exited non-zero. The variant `installed` serves a pip-installed plugin from `ERGO_VENV`.

### Validation: long context and numerics (#7, #17, #6)

Two stdlib-only probes. Every request carries its own `cache_salt`, so none reads the prefix cache: a TTFT is a full
prefill, and a rerun on the same server is a real rerun.

- **`scripts/needle_probe.py <url>`** runs needle-in-a-haystack over prompt lengths (`--lengths 8k,32k,128k`,
  k = 1000) × needle depths (`--depths 0.1,0.5,0.9`). A random 6-digit code, tied to a random name, hides in filler
  that differs per request, and the question at the end asks for it. Requests are streamed chat completions with
  thinking off, one at a time; the answer is read from `content`. Prompts are sized with the server's `/tokenize`.
  Lengths beyond its `max_model_len` (from `/v1/models`) are skipped with a note. Each row records target and actual
  tokens (`usage`), pass/fail with the answer, TTFT and total time. It exits 1 only on failed requests
  (`--require-pass`: also on wrong answers).
- **`scripts/quality_probe.py run <url> --out A.jsonl`** decodes the fixed set `scripts/data/quality_prompts.jsonl`
  greedily (128 tokens, thinking off) and saves token ids, logprobs and the top-5 alternatives. The set has 24
  prompts: code, math, prose, tool calls, and four of 2.5K–7.8K tokens.
  **`compare A.jsonl B.jsonl [--noise A2.jsonl]`** gives the first divergence and the agreement before it, the
  exact-match rate, mean/p99/max |Δlogprob| on the shared prefix, each flip's swing, and a verdict (`CONSISTENT` or
  `DRIFT`). Greedy decoding here is not reproducible run to run, so `--noise` (A's configuration, run again) makes
  the limits relative to that noise floor.

**On a node:** `qsub -A <project> -v VARIANTS=quality,AGENTS=0 scripts/pbs_serve_probe.sh` (35–45 min). It serves
BF16 KV, then FP8 KV, both at 131072 tokens. On each server it runs:
- TTFT rows at `bench.py`'s prefill lengths, 2K/8K/16K (`PREFILL_LENS`). `bench.py` loads the model in-process, so
  it can't run next to a server.
- The quality run. BF16 runs it twice, to measure the noise floor.
- The needle grid (`NEEDLE_LENGTHS`, `NEEDLE_DEPTHS`).

FP8 is then compared with BF16. The `quality_torch` variant compares the torch path (`ERGO_TRITON=0`) with
`QUALITY_BASE`, a `quality.jsonl` from an earlier job. Wrong needles and `DRIFT` verdicts go to `summary.txt` without
failing the job; failed requests fail it.

**First node run** (job 9159870; details in `docs/JOURNAL.md`):
- Needles 9/9 at up to 128K in both BF16 and FP8 KV.
- FP8 vs BF16: CONSISTENT. Mean |Δlogprob| 0.0173, against a BF16 run-to-run floor of 0.0135.
- The floor itself is high for greedy decoding: only 9/22 outputs identical between two BF16 runs.
- NaN logprobs in 2/24 prompts of the first BF16 run, not reproducible on rerun (#6).

The verdict's limits are still the provisional ones (mean |Δlogprob| ≤ max(0.05, 2× the floor), and no more wide flips
than 2× the floor's), until that noise is understood.

### Agent workload (#15, #16)

**`scripts/agent_bench.py <url>`** (stdlib) loads an endpoint as a swarm of coding agents does. Each level runs S
sessions at once (`--levels 8,16,32,64`), one level after another. A session is a multi-turn conversation of streamed
chat completions with tools:
- **Turn 1** sends a coding agent's system prompt, nine tool schemas and a first user message (environment,
  AGENTS.md, task): ~4K tokens (`--prefix-tokens`).
- **Each turn** appends the reply, reasoning included as `/v1/messages` harnesses send it (`--history-reasoning drop`
  for the others), and ~2K tokens of tool output ±50% (`--tool-tokens`, `--tool-spread`): a numbered file for Read,
  matches for Grep, a pytest log for Bash. Then the session idles 2–10 s (`--gap`) while the tool runs.
- **Prefixes.** Sessions differ from their first token and each carries its own `cache_salt`, so none shares KV with
  another; within a session, each prompt extends the last.
- **Sessions end** after 24 turns (`--turns`; contexts reach ~60K) or before they would pass `max_model_len`, and the
  slot starts a new session. Given several endpoints, slot *i* sticks to endpoint *i* mod *n*.
- **Thinking is on**, with `max_tokens` 256 + 1024 (`--max-tokens`, `--reasoning-tokens`): room for the reply after
  the reasoning. Nothing reserves it, so turns that spend it all on reasoning are counted as starved. Sampling is
  Ergo's `generation_config` (temperature 1.0, top_p 0.99).

A level lasts `--budget` 540 s, and turns keep starting until its end, so the load stays steady. Turns that start in
the first 60 s (`--warmup`, with staggered starts) or the last 120 s (`--grace`) are not measured; the grace gives the
measured turns time to finish. At the budget, requests in flight are cut. A measured turn cut there is censored: its
TTFT and its decode speed so far count, its length does not. Per level, in a table and in JSONL (`--out`):
- turns measured, censored (cut) and failed; aggregate tok/s by the client and by the server's own counter;
- TTFT p50/p90/p99 and the server's queue-time p90; decode tok/s p50/p10, from the stream's continuous usage stats;
- context mean and max; **hit%**, cached prompt tokens over prompt tokens from `/metrics`
  (`vllm:prompt_tokens_cached_total`, counted once per request; vLLM's prefix-cache lookup counters count a request
  again at every step it waits for KV space, so their ratio stays in the JSON only); and **lost**: turns whose cached
  tokens fell below half the session's previous prompt, i.e. its KV was evicted while it idled;
- peak KV usage, running requests (mean, peak), waiting requests (peak) and preemptions;
- reasoning vs reply tokens per turn, the share of turns with a tool call, and starved turns (cut at `max_tokens`
  before any reply).

Breakdowns by context length and by turn follow. vLLM's KV usage counts only running requests: an idle session's
prefix can be evicted without moving it, so watch **hit%** and **lost**, not the usage. Queue time and cached tokens
need the server flags `--enable-per-request-metrics` and `--enable-prompt-tokens-details`; the `agent_bench`
variants set both. It exits 1 if a request failed or a level measured nothing.

**On a node** (workload seed 1 by default, so both layouts get the same sessions):

```bash
# 1 node, TP=4 x PP=3, BF16 KV (VARIANTS=agent_bench_fp8 for FP8 KV), max_model_len 131072: ~47 of 60 min
qsub -A <project> -v VARIANTS=agent_bench,TESTS=0,AGENTS=0 scripts/pbs_serve_probe.sh
# 2 nodes, TP=4 x PP=6, through Aegis; PYTHONPATH selects Aegis PR #8 (8-stream staging, ~5 min to healthy): ~45 min
qsub -A <project> -l select=2 -v "AEGIS_CONFIG=$HOME/wt/aegis-stage-par2/configs/ergo_2node.yaml,PYTHONPATH=$HOME/wt/aegis-stage-par2/src,BENCH=1" scripts/pbs_aegis_validate.sh
```

The knobs are `AGENT_LEVELS` (space separated: `qsub -v` splits on commas), `AGENT_BUDGET`, `AGENT_SEED` and
`AGENT_ARGS` (any other flag). Aegis's single-stream config (`~/wt/aegis-ergo/configs/ergo_2node.yaml`) takes ~20 min
to launch, so pair it with `AGENT_BUDGET=420`. In 9 minutes contexts reach only ~20–40K. One node's BF16 pool holds
~1.27M tokens; `AGENT_LEVELS="16 32",AGENT_BUDGET=1200,AGENT_ARGS="--tool-tokens 6000"` brackets that limit in one job
(about 1.0M tokens resident at 16 sessions and 1.8M at 32, by the estimate in the journal).

**Reading it.**
- **#16, per-token latency of PP=6:** compare the 2-node row with the 1-node row at the same S.
- **#16, equal node count:** compare the 2-node row at S with the 1-node row at S/2, since two 1-node endpoints at S/2
  sessions each are independent under sticky routing.
- **ExaForge #22:** the knee is the S at which **lost** and the TTFT tail climb, then preemptions. The admission limit
  per endpoint is the largest S below it; at S above `max_num_seqs` (64), waiting requests show the batch cap instead.
- **Status:** written and tested on CPU; the node runs are pending.
### NaN hunt (#20)

Job 9159870 got HTTP 400 `Out of range float values are not JSON compliant: nan` for two of 24 greedy requests with
`logprobs`, which a rerun on the same server did not repeat. To find where the NaN enters:

- **`ERGO_NAN_CHECK=1`** (server env) checks `torch.isfinite` at every stage boundary of every layer: QKV, QK-norm +
  RoPE, attention, `wo`, both residual-norm boundaries, layer 0's dense MLP, and in the MoE the shared expert, router
  logits, routes, remap, GEMM1, ReLU², GEMM2, the per-expert norm + gather and the all-reduce; plus each stage's input,
  the final norm and the logits. Permuted MoE buffers are checked only on the rows the kernels write, and remap's
  bookkeeping is validated (each local route on its own row, inside its expert's segment). The first non-finite site
  of a forward pass is logged at ERROR, once per (layer, site), with the ranks, rows, tokens and positions, the MoE
  routes, and whether the site's inputs were finite. Every line starts with `ERGO_NAN`. Each check syncs, so serve
  eagerly. Off, nothing runs: the call sites are `if` guards.
- **`ERGO_NAN_REPLAY=1`** also reruns each local kernel on the same inputs and compares bit for bit, which catches
  races and reads of unowned memory that leave finite garbage. Collectives and the attention op are never rerun: a
  rerun on one rank would hang the others, and attention writes the KV cache. **`ERGO_NAN_DUMP=<dir>`** saves a small `.pt` per
  report.
- **`scripts/nan_probe.py run <url> --out nan.jsonl --passes c16x2,c1x1`** sends the quality prompt set in passes (16
  at once twice, then one at a time) and counts the NaN responses per prompt and pass. **`reports serve.log
  --requests nan.jsonl`** summarizes the server's reports and flags NaN responses that no report covers (a NaN after
  the logits).

**On a node:** `qsub -A <project> -v VARIANTS=nanhunt,TESTS=0,AGENTS=0 scripts/pbs_serve_probe.sh` (~50 min). It
serves with the checks and replays on, Triton kernels first, then the torch path (`ERGO_TRITON=0`), and runs the probe
right after each start (`NANHUNT_PASSES`, `NANHUNT_MAX_TOKENS`, `NANHUNT_DEADLINE`, `NANHUNT_REPLAY`, `NANHUNT_BUDGET`).
Each variant's `nanhunt.txt` has the first-NaN sites; `ergo_nan.log` has the raw lines.
**Against transformers' Ergo** (#6): `qsub -A <project> -v VARIANTS=hfref,TESTS=0,AGENTS=0 scripts/pbs_serve_probe.sh`
(~35 min).
- Before any server starts, `scripts/hf_reference_logits.py` runs the real checkpoint through transformers' own Ergo
  modules, one layer at a time on tile 0. It uses the `~/.venvs/ergo-ref` venv (transformers 5.26.0; recipe in
  `tests/reference/test_hf_forward.py`).
- Then two servers get the same token ids as prompt-logprob requests: one with the plugin's BF16 logits, one with FP32
  logits (`--hf-overrides '{"head_dtype":"float32"}'`).
- `summary.txt` gives top-1 agreement and |Δlogprob| per prompt and overall.

`docs/reference_audit.md` lists every difference between the two implementations, and the CPU tests that cover each
(`tests/reference/`).

## Gotchas

- The `vllm_env` conda env under `FRAME-IDP/.../miniforge3/envs` is empty. Use `module load frameworks` (2026.1.0: vLLM
  0.26.1.dev, PyTorch 2.13 XPU).
- In non-interactive zsh, `module` isn't defined until `/etc/zsh.zshrc.local` is sourced; `scripts/env.sh` does this.
- vLLM logs `Loading weights took 531058 s`. The timer is wrong; trust `Model loading took … 418 s`.
- Startup takes about 10 minutes cold, so a 1-hour debug job leaves about 45 minutes of use. Later runs in the same job
  start in about 2.5 minutes, because the weights are already in the page cache.
- The first call after startup JIT-compiles the Triton kernels (a few seconds); `bench.py` does a warmup first.

## Roadmap

| Area | Issues |
|---|---|
| Throughput | [#1 Triton fused kernels](../../issues/1) (first round done, see Performance) · [#4 graph capture / torch.compile](../../issues/4) (decode graphs done; torch.compile open) · [#11 speculative decoding (Ergo-dspark)](../../issues/11) · [#12 benchmark & profiling harness](../../issues/12) |
| Features | [#2 tokenizer, chat template, reasoning/tool parsers](../../issues/2) · [#3 `vllm serve` for agent harnesses (OpenAI Chat/Responses, Anthropic Messages)](../../issues/3) |
| Agent serving | [#15 agent-workload benchmark](../../issues/15) · [#16 two-node endpoints (TP=4 × PP=6)](../../issues/16) · [#17 FP8 KV cache](../../issues/17) · [#14 pip-installable plugin](../../issues/14) |
| Fidelity | [#5 MXFP8 activations](../../issues/5) · [#6 accuracy validation](../../issues/6) · [#7 long-context validation](../../issues/7) |
| Ops | [#8 PBS jobs & multi-node](../../issues/8) · [#9 startup time](../../issues/9) · [#10 CPU tests & CI](../../issues/10) · [#13 upstream to vLLM](../../issues/13) |

## Engineering journal

[`docs/JOURNAL.md`](docs/JOURNAL.md) has the current status, how to resume, and a dated log of what was tried, measured
and learned (including failed attempts). Read it before contributing.

## Credits and license

The model code is adapted from vLLM (Apache-2.0), PR #71117. This repository is Apache-2.0. Model weights are under the
[Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md).
