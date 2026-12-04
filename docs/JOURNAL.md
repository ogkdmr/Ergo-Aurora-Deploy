# Engineering journal: Ergo on Aurora

Read this before working on the repo, and append to it after. Entries are newest last. Each entry records what was
done, what was learned, what comes next, and failed attempts as well as successes. Job IDs refer to PBS jobs on
Aurora; their logs are under `logs/` in the checkout that submitted them (gitignored).

## Resume here (status as of 2026-12-03)

**Goal.** Serve Amazon Ergo (1.1T MoE, MXFP4) on Aurora as the backend of many parallel coding agents (Codex, Claude
Code, Hermes, Pi). Endpoints are launched by **Aegis** (`ogkdmr/Aegis`, `~/phd/Aegis`) through **ExaForge**
(`ogkdmr/ExaForge`, `~/postdoc/ExaForge`; plan and journal in its `plans/swarm.md`). This repo provides the vLLM
plugin, kernels and serving recipe.

**Works today (on `main`):**
- One node, TP=4 × PP=3, offline generation.
- Fused Triton kernels, on by default: 1.79× batch-1 decode.
- Opt-in XPU decode graphs: a further 1.26–1.55× at batch 1.
- Bench/profiling harness and PBS job scripts.

**In flight:**

| Work | Where | State |
|---|---|---|
| #2 chat features (tokenizer, renderer, `ergo` parsers) | branch `chat-features`, worktree `~/ergo-chat` | CPU-verified (66 tests). Node test job 9158521 pending. |
| #3 `vllm serve` for harnesses | same branch: `scripts/serve_ergo.sh`, `scripts/probe_api.py`, `scripts/pbs_serve_probe.sh` | Job 9158521 tests all three routes plus OpenClaude and Claude Code. |
| Aegis stack and Ergo launch (ExaForge #14, #16–#18) | Aegis branch `ergo-support`, worktree `~/wt/aegis-ergo` | Subagent implementing; draft PR to follow. |
| Ergo as swarm backend (ExaForge #19) | ExaForge branch `ergo-backend`, `~/wt/exaforge-ergo` | Subagent implementing. |
| Swarm Phase 1 core, adapters, KV admission (ExaForge #13, #20–#22) | ExaForge branch `swarm-phase1`, `~/wt/exaforge-swarm` | Subagent implementing. |

**Next (in order):**
1. Merge #2/#3 after node validation.
2. Make the plugin pip-installable (#14).
3. Agent-workload benchmark (#15) and FP8 KV (#17).
4. Long-context and allocator check (#7).
5. Two-node endpoints (#16).
6. Accuracy validation (#6).
7. The remaining items, as listed in the README roadmap.

**Ground rules.**
- Test on a debug node before pushing.
- Atomic commits, authored `ogkdmr <ogokdemir@uchicago.edu>`, with no co-author trailers.
- Features go on branches; merge to `main` only after node validation.
- Never use bare `git stash`: worktrees share the stash.
- The debug queue allows one running and one queued job per user.
- Compute nodes refuse SSH from login nodes. Use batch jobs (`scripts/pbs_*.sh`) or `qsub -I` inside `screen`.

## 2026-12-02: first deployment
- **Downloaded** the MXFP4 checkpoint: 626 GB in 65 shards, about 2 min from a login node with `hf download --max-workers 16`. Sizes verified against the HF API.
- **No usable vLLM had Ergo.** The `vllm_env` conda env is empty, and the ALCF `frameworks/2026.1.0` module (vLLM 0.26.1.dev, Aug 2026) predates Ergo (released 2026-12-01). Upstream vLLM PR #71117 is NVIDIA-only: CUDA ops, and a per-expert norm that is hooked only into DeepGEMM/Marlin/Triton/TRT-LLM experts.
- **Wrote an out-of-tree plugin** (`plugin/vllm_ergo_xpu`):
  - torch versions of the fused ops;
  - MoE on `vllm_xpu_kernels.XpuFusedMoe`. It replays the remap → GEMM1 → ReLU² → GEMM2 steps and applies the per-expert RMSNorm before `moe_gather`. The checkpoint layout `[E, out, in/2]` is what the kernel expects;
  - manual expert parallelism inside the TP group, with partial sums all-reduced;
  - pipeline parallelism, passing only the FP32 residual between stages;
  - a rank-local loader. vLLM's default loader would read all 626 GB on every rank.
- **Why TP=4 × PP=3:** 64 query heads and 8 KV heads rule out TP=12, and data-parallel attention would replicate about 50 GB of non-expert weights on every tile.
- **Results:** MoE kernel test vs. a torch MXFP4 reference, relative error 4e-3. Full model: 47.6 GiB weights/tile, 636 s startup, 6.2 tok/s single stream, 135 tok/s at batch 32. Outputs coherent.
- **Gotchas:**
  - zsh needs `/etc/zsh.zshrc.local` sourced before `module` works.
  - Compute nodes refuse SSH, so I used `screen` + `qsub -I`.
  - vLLM's "Loading weights took 531058 s" is a timer bug.

## 2026-12-03: Triton kernels, benchmark harness (#12, #1)
- `scripts/bench.py` and `scripts/pbs_bench.sh`: unattended A/B of variants on one node, where later variants hit the warm page cache. `scripts/profile_summary.py` summarizes the profiles.
- **Profile of the torch path:** about 45k kernels per 16-token window, with time spread over elementwise chains.
- **Fused four kernels:** residual-norm boundary, QK-norm + RoPE, per-expert norm + gather, router. Measured in job 9157644:
  - batch-1 inter-token latency 161.5 → 90.4 ms;
  - batch 32: 120 → 163 tok/s;
  - 8K TTFT 3.83 → 2.49 s.
- **Rejected** (measured, then the code was removed):
  - a single all-reduce per MoE layer: no gain;
  - TP=2 × PP=6: slower.
- **After fusion,** about 85% of device time sits in `oneccl_invoke_barrier`. Ranks wait on each other's eager host-side launches, which pointed to graph capture next.
- HEAD verified with defaults (job 9157850): 29/29 tests pass, 11.7 tok/s single stream, 181.5 tok/s at batch 32.

## 2026-12-03: XPU decode graphs (#4)
- This vLLM gates XPU graphs behind `VLLM_XPU_ENABLE_XPU_GRAPH=1`. `FULL_DECODE_ONLY` needs no torch.compile (compilation mode 0), and flash-attention on XPU reports `UNIFORM_BATCH` support.
- **Capture works:** the Triton kernels, MXFP4 GEMMs and oneCCL all-reduces all capture and replay. Graph memory is 0.29 GiB per tile.
- **Results** (same-job comparisons, jobs 9158151 and 9158333):
  - B=1: 82.5 → 65.4 ms and 99.9 → 64.6 ms;
  - B=8: about even;
  - B=32: 4–6% slower.
- **Surprise:** capturing only sizes 1–8 made B=32 much slower (118 vs. 163 tok/s), so capture every size up to `max_num_seqs`. The cause is not understood.
- **Learned:** greedy output is not bit-reproducible even eager vs. eager across runs. Divergence started at tokens 9, 9 and 28, likely from all-reduce ordering, so token-identity can't be used as a correctness test. A logprob comparison belongs in #6.
- **Batch-1 eager latency varies 82–100 ms between nodes.** Always compare variants within one job.

## 2026-12-03: chat features (#2) and the agent-serving pivot
- **The user's goal became explicit:** Ergo endpoints as `BASE_URL`s for many parallel agents, deployed via Aegis/ExaForge. Consequences:
  - #3 becomes `vllm serve` instead of a FastAPI wrapper. This vLLM already serves `/v1/chat/completions`, `/v1/responses` and `/v1/messages` (Anthropic).
  - The workload is KV-capacity-bound, not decode-bound.
  - New issues #14–#17 here, and ExaForge #16–#22 (Aegis work is tracked in ExaForge).
- **KV math** (from config.json):
  - 4 KiB per token per layer;
  - only the 16 global layers grow with context: 64 KiB/token;
  - the 48 sliding-window layers are capped at 512 tokens, about 96 MiB per sequence;
  - so about 8 GiB per agent at 128K context;
  - 1 node ≈ 136 GiB of KV ≈ 16 agents at 128K; 2 nodes (TP=4 × PP=6) ≈ 800 GiB.
  - vLLM's reported "KV cache size" counts all 64 layers per token, so it understates long-context capacity. Verify in #7.
- **Chat port** (subagent, branch `chat-features`):
  - SentencePiece `ErgoTokenizer`, a native renderer, and `ergo` reasoning and tool parsers on vLLM's parser engine;
  - `MODELS_CONFIG_MAP` switches `tokenizer_mode` to `ergo`;
  - 66 CPU tests, including 30 renderings checked against the real `chat_template.jinja`.
  - **Not ported:** xgrammar structural tags. So `tool_choice` required or named, and structured outputs, don't work with this tokenizer in vLLM 0.26; `auto` works.
- **Correction from the user:** Aegis's MPI-broadcast weight staging is its core design point, so keep it. 626 GB must be verified to fit node-local `/tmp` (ExaForge #18); don't bypass it.
- **Submitted job 9158521** (`scripts/pbs_serve_probe.sh` on `chat-features`). It covers:
  - node facts (`/tmp`, memory) and pytest on GPU;
  - `vllm serve` with the `ergo` parsers;
  - `probe_api.py` on all three routes;
  - ExaForge `vllm_probe.py smoke`;
  - headless OpenClaude and Claude Code;
  - ExaForge's shared-prefix load test at concurrency 1–64.

## 2026-12-03: `vllm serve` end to end for agent harnesses (job 9158521)
- **Ran** `scripts/pbs_serve_probe.sh` on branch `chat-features`.
  - pytest on GPU: **95 passed**.
  - `vllm serve` healthy after 560 s, loading from Lustre.
- **`scripts/probe_api.py`: everything passes except one check.**
  - Chat Completions: answer in `content`, reasoning separate (non-streaming and streaming), tool call, multi-turn tool loop.
  - Responses (Codex): text, `function_call`.
  - Messages (Claude Code): thinking + text blocks, `tool_use`, SSE stream.
  - **FAIL `enable_thinking=false` (non-streaming): `content` came back null.** The server calls the parser's non-streaming `parse()` without the prompt, so the parser started in the reasoning state. Fixed on the branch (8c8e05a) by reading `enable_thinking` from the `chat_template_kwargs` the server passes, as vLLM's gemma4/nemotron parsers do. The CPU test had hidden the bug, because it called `adjust_initial_state_from_prompt` by hand. The test now builds the parser exactly like the server. Needs a node re-check.
- **ExaForge `vllm_probe.py smoke`:** streaming and non-streaming tool calls PASS.
- **Headless agents:** both completed a 2-turn Bash task and answered `391`.
  - OpenClaude via `OPENAI_BASE_URL`.
  - Claude Code via `ANTHROPIC_BASE_URL=http://localhost:8000` with an isolated HOME. Its only output was a harmless `unrecognized_model` warning.
- **ExaForge shared-prefix load test** (3000-token prompts, 256 new tokens, eager):

  | concurrency | aggregate tok/s | per request tok/s |
  |---|---|---|
  | 1 | 10.8 | 10.8 |
  | 8 | 69.5 | 9.0 |
  | 32 | 182 | 5.9 |
  | 64 | 297 | 4.8 |

  97% prefix-cache hits, 0 preemptions. Throughput keeps rising past 32 concurrent, so `max_num_seqs=64` is worthwhile.
- **Node facts:** `/tmp` and `/dev/shm` are separate **504 GB tmpfs** mounts sharing **1134 GB RAM**, so the 626 GB checkpoint can't be staged to `/tmp` alone. Multi-target staging is proposed in ExaForge #18 and passed to the Aegis branch. 2-node endpoints would need only about 313 GB per node.
- **Next:** re-check `no_thinking` on a node, then merge `chat-features`. After that, the pip package (#14), the agent-workload bench (#15) with FP8 KV (#17), and the allocator check (#7).

## 2026-12-03: decode graphs hang on a long Claude Code request (job 9158615, in progress)
- **Variant `graphs`** (decode graphs, `--max-model-len 131072`, 64 sequences, branch `chat-features` with the parser fix). Healthy after 601 s. Graph memory 0.17–0.36 GiB per tile.
- **probe_api:** all 12 checks PASS. **The `enable_thinking=false` fix is confirmed on GPU** (content `391`). ExaForge smoke PASS. OpenClaude PASS.
- **Claude Code: exit 124** (300 s timeout). At 23:04:22 the engine died with `TimeoutError: RPC call to sample_tokens timed out` → `EngineDeadError`, so every later request failed (bench: 0 ok; Connection refused).
  - Claude Code's first request carries a ~22K-token prompt.
  - The same request succeeded in eager mode the day before (job 9158521).
  - Earlier graph benchmarks used only short prompts and 2K/8K prefills.
- **Working hypothesis:** full decode graphs mishandle long contexts, or long contexts mixed with chunked prefill, for example attention metadata or workspace sized at capture time. **Graphs must stay off for agent serving until this is diagnosed.** The `graphs_fp8kv` variant (also graphs) is running next in the same job and will add evidence.
- **Lesson:** benchmark prompts must include agent-sized (20K+) contexts before any setting becomes a serving default.

## 2026-12-04: capacity, FP8 KV, graph-hang repro; chat-features merged (job 9158755)
- **Eager, production settings** (128K max length, 64 sequences): all 12 probe checks pass, with the stricter exact-answer and tool-call leak checks, plus ExaForge smoke.
- **KV capacity** (`kv_probe.py`, distinct 60K-token prompts):
  - one context = **5.4%** of the pool in BF16 (about 18 per node), **3.0%** with `--kv-cache-dtype fp8` (about 33 per node, 1.8×);
  - effective cost ≈ **123 KiB/token**. That is twice my theoretical 64 KiB (global layers only), but well below 256 KiB (no sliding-window freeing), so vLLM's hybrid allocator frees most out-of-window blocks, not all. Per-PP-stage pools and group/page granularity are plausible causes; to be confirmed in #7.
  - **Mistake:** the 16 × 60K level was not a capacity measurement. With `--max-tokens 32`, early requests finished and freed their KV while later ones were still prefilling: peak usage 10.3%, about 2 resident. `kv_probe.py` now tracks peak running requests and flags such rows. A rerun with enough decode tokens is needed.
- **FP8 KV:** serves correctly and passes all probe checks. Quality beyond that is untested (#6/#17).
- **Graph-hang repro:** one 22K-token request under decode graphs completes fine (8.6 s), so length alone is not the trigger. The next suspects are concurrent long prefill + decode, or something specific to Claude Code's requests (e.g. `max_tokens` 32000, many tools). Next: graphs with 2–4 concurrent 22K requests, and Claude Code with request logging (`--enable-log-requests`).
- **Merged `chat-features` into `main`** (cec8544): tokenizer, renderer, parsers, serving scripts and probes. CPU suite 66 passed, 29 GPU tests skipped. README gains "Serving agents": recipe, compatibility matrix, limits, capacity and load numbers.
- **ExaForge PRs #23/#24:** three Copilot review rounds. 11 findings, all valid, all fixed with regression tests. Round 3: no open issues on either PR.
- **Aegis PR #7:** draft, 165 tests. The `aegis-ergo` conda env is created for node validation (`~/.conda/envs/aegis-ergo`, editable install of `~/wt/aegis-ergo`).

## 2026-12-04: Ergo launched through Aegis (jobs 9158862, 9158909)
- **`scripts/pbs_aegis_validate.sh`:** runs `aegis launch` (branch `ergo-support`, env `~/.conda/envs/aegis-ergo`) inside a debug allocation, then the API probe and ExaForge's `smoke --expect-reasoning`.
- **9158862 failed, on two Aegis bugs**, both fixed on the branch (e407dcd, 64ceb9d):
  - a Hub gating query for the served name `ergo` hung about 9 min on a compute node;
  - a bare `FileNotFoundError: mpiexec`, because my zsh wrapper had loaded no modules.
- **9158909 passed.**
  - **Staging:** 312 GB to /tmp + 314 GB to /dev/shm by MPI broadcast, in 822.6 s (0.76 GB/s), then 32 symlinks.
  - **Healthy:** in **140.6 s** (vs 560–600 s from Lustre). vLLM's weight load took **32 s vs about 400 s**.
  - **Checks:** all 12 probe checks and ExaForge smoke pass.
  - **Trade-off:** on one node the first launch is slower in total (963 s), but restarts and multi-node launches benefit (#9).
- **Next:** ExaForge integration job (Ergo preset + toy swarm, job 9158967), Aegis gpt-oss regression, faster staging.

## 2026-12-04: KV capacity measured with resident contexts (job 9159060)
- **Setup:** `eager_cap` / `fp8_cap` variants of `scripts/pbs_serve_probe.sh`. 16 distinct 60K-token prompts, 2048 new tokens each, so all 16 stay resident.
- **Result:** `peak_running` 16, 0 preemptions.
  - **BF16:** peak KV usage **75.8%** → pool ≈ 1.27M tokens ≈ **21 × 60K** (≈10 × 128K) contexts per node, ≈110 KiB/token effective.
  - **FP8:** **38.2%** → ≈ 2.51M tokens ≈ **41 × 60K** (≈20 × 128K), i.e. **1.98×** BF16.
- **Earlier single-request numbers were slightly pessimistic** (5.4% and 3.0% per context → about 18 and 33).
- **Speed:** 16 × (60K prefill + 2048 decode) took 911 s in BF16 and 980 s in FP8, so FP8 KV is slightly slower. A speed and quality comparison is still pending (#17, #6).
- **For swarm sizing (ExaForge #22):** with FP8 KV, a single node keeps about 40 agents' 60K contexts resident. Re-prefilling an evicted context costs about 18 s.

## 2026-12-04: decode-graph hang reproduced without any agent (job 9159394)
- **`eager_conc` (control)** handles concurrent 22K-token requests: 2 → 4.84% peak KV, 4 → 8.47%, 0 preemptions, about 2.1% per 22K context. OpenClaude and Claude Code both PASS in the same job.
- **`graphs_cc`:** 2 concurrent 22K-token requests under `FULL_DECODE_ONLY` graphs hang the engine. The failure is `TimeoutError: RPC call to sample_tokens timed out` → `EngineDeadError`, and both agents then fail. Bounded shutdown worked: the server group ignored SIGTERM and was SIGKILLed after 60 s, so the job did not burn its walltime.
- **The trigger is concurrent long contexts under graphs.** One 22K request under graphs is fine (job 9158755), and the Claude Code hang (job 9158615) is the same failure. It probably sits in multi-sequence graph replay with long sequence lengths (XPU attention metadata or workspace sized at capture, or PP microbatch interleaving of replayed and eager steps); not root-caused.
- **Decision:** graphs stay opt-in and documented as unsafe for agents. Next steps for #4 if it's ever worth it: capture only size 1 (does multi-seq replay cause it?), get a minimal non-PP reproducer, and report it to the vLLM XPU maintainers.

## 2026-12-04: first 2-node Ergo endpoint (TP=4 × PP=6, 24 tiles) via Aegis (job 9159396)
- **Launch:** Aegis `ergo-support` (`configs/ergo_2node.yaml`, Aegis HEAD 6dae7cc) via `scripts/pbs_aegis_validate.sh` (`-l select=2`, `KVCAP=1`).
  - Each node broadcast-staged the full checkpoint over /tmp + /dev/shm.
  - Preflight 11 s; endpoint ready **100 s** after staging; 1209 s for the whole launch, mostly staging.
- **Probes:** all 12 API probe checks and ExaForge `smoke --expect-reasoning` pass.
- **KV capacity:**
  - 16 × 60K resident contexts use **8.9%** of the pool (1-node BF16: 75.8%), so ≈ 10.8M tokens ≈ **179 × 60K contexts per endpoint, ≈ 90 per node: ≈4.3× the 1-node density**.
  - vLLM reports `GPU KV cache size: 8,898,607 tokens` and `Maximum concurrency for 131,072 tokens per request: 67.89x`.
  - The 16 × (60K prefill + 2048 decode) work took 956 s, about the same as 1 node (911 s).
- **Conclusion for long-horizon agents:** 2-node endpoints are far better per node than 1-node ones, beyond the ≈3× estimate in #16. Decode speed per sequence at 2 nodes still needs a measurement, the agent benchmark (#15).
