# Engineering journal: Ergo on Aurora

Read this before working on the repo, and append to it after. Entries are newest last. Each entry records what was
done, what was learned, what comes next, and failed attempts as well as successes. Job IDs refer to PBS jobs on
Aurora; their logs are under `logs/` in the checkout that submitted them (gitignored).

## Resume here (status as of 2026-12-04 07:10 UTC)

**Goal.** Serve Amazon Ergo (1.1T MoE, MXFP4) on Aurora as the backend of many parallel coding agents (Codex, Claude Code,
OpenClaude, Pi, Hermes). Endpoints are launched by **Aegis** (`ogkdmr/Aegis`) through **ExaForge** (`ogkdmr/ExaForge`; its
plan and journal live in `plans/swarm.md`). This repo provides the vLLM plugin, kernels and serving recipe.

**Merged and node-validated:**
- *This repo:*
  - plugin with fused Triton kernels (#1);
  - chat features and `vllm serve` for all three agent protocols (#2, #3);
  - bench and profiling harness (#12);
  - pip package and CPU CI (#14, PR #18).
- *Aegis:* PR #7, which adds the current-stack module mode, TP×PP and multi-node instances, multi-target broadcast staging and
  fail-fast.
- *ExaForge:*
  - #23, swarm Phase 1;
  - #24, the Ergo backend;
  - #26, swarm hardening;
  - Aegis pin bumped to e8704d5.

**Key measurements** (README "Serving agents" and "Performance"):
- Decode, eager with Triton: ~11 tok/s single stream, ~300 tok/s aggregate at 64 concurrent. Prefill: 3.3K tok/s.
- KV capacity, 1 node: ~21 × 60K contexts in BF16, ~41 with FP8 KV.
- 2-node endpoint (TP4×PP6): ~179 × 60K contexts per endpoint, about 4.3× the density per node.
- Aegis staging: 626 GB in 823–1071 s; then healthy in ~130 s.
- All five harnesses pass the toy swarm against real Ergo.

**Open, by area:**
- *ExaForge #25 (Codex/Pi/Hermes adapters):* Copilot round-2 fixes, then a merge of main (with #26), a final 5-harness node run,
  and the merge itself. It closes ExaForge #20, #8 and #9.
- *Serving:*
  - #4: decode graphs hang with concurrent long contexts; serve eagerly;
  - #17: FP8 KV quality;
  - #7: needle tests;
  - #15: agent-workload benchmark, including 2-node decode latency;
  - #16: decide the 2-node vs 1-node policy.
- *Not started:* #5 (MXFP8), #6 (accuracy), #8 (PBS/multi-replica, largely covered by Aegis), #11 (dspark speculative decoding),
  #13 (upstream), #10 (XPU tests).
- *ExaForge:* #18 and #19 need a 16-node run; #22 needs a live admission run; #27 holds the Aegis follow-ups; plus #10, #11,
  #12 and #15.

**Ground rules.**
- Test on a debug node before merging.
- Copilot speaks in two channels: inline comments and conversation comments from its cloud agent. Read both.
- Atomic commits authored `ogkdmr <ogokdemir@uchicago.edu>`, with no co-author trailers.
- Never use bare `git stash`.
- The debug queue allows 1 running and 1 queued job.
- Never edit a worktree that a queued or running job reads.
- Lessons are in `tasks/lessons.md`, which is local.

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

## 2026-12-04: pip package and CPU tests in CI (#14, #10; branch `pip-package`)
- **Package.** `pyproject.toml` builds `vllm-ergo-xpu` 0.2.0 from `plugin/`, with the `vllm.general_plugins` entry point and no dependencies (vLLM, torch and triton-xpu come from the frameworks module). The version lives in `vllm_ergo_xpu.__version__`. `register()` logs it next to vLLM's version and warns, without failing, when vLLM is outside `==0.26.*`. `bench.py` JSON records both versions.
- **Verified on a login node** in a throwaway `--system-site-packages` venv over the frameworks python, with `PYTHONPATH` unset and `PYTHONNOUSERSITE=1`:
  - `pip install --no-deps --no-build-isolation .` installs the 9 modules and the entry point, and nothing else;
  - vLLM's own `load_general_plugins()` registers ErgoForCausalLM, the `ergo` tokenizer, renderer and both parsers, and `ModelConfig` resolves the real config.json to ErgoForCausalLM with `tokenizer_mode` `ergo`;
  - the full test suite passes against the installed package;
  - with `PYTHONPATH=plugin` added, vLLM still sees one `ergo_xpu` entry point (the checkout's), and a second `register()` changes nothing.
- **Learned:**
  - The hand-written dist-info is still needed. Without it a `PYTHONPATH=plugin` checkout imports fine, but vLLM finds no entry point and serves without Ergo. Kept, renamed to 0.2.0, and tied to `pyproject.toml` by a test.
  - **In a `--system-site-packages` venv, `vllm` on `PATH` never loads the plugin:** it is the module's script, with the module's python in its shebang. `<venv>/bin/python -m vllm.entrypoints.cli.main serve` does load it. On the login node only the latter logged `vllm-ergo-xpu 0.2.0 registered`, before both stopped at "Failed to infer device type". Aegis's `frameworks_module` mode runs the module's `vllm`, so it keeps `PYTHONPATH` (ideally on a `pip install --target` snapshot). Its conda-pack mode should get the plugin installed into the pack.
  - pip run with `PYTHONPATH=plugin` set takes the checkout for the installed copy ("Not uninstalling ... outside environment") and leaves the old version in place.
  - Importing vLLM runs `dictConfig`, which resets the handlers of existing loggers under `vllm.`. That is harmless for the plugin, which vLLM always imports after itself, but a test attaching a handler must import vLLM first.
- **CI** (`.github/workflows/ci.yml`): ruff 0.11.6, plus the CPU tests on CPU torch 2.13.0 and transformers 5.14.1 against the installed package, with `ERGO_TRITON=0`. Tests that need vLLM, triton, an XPU or the checkpoint skip with a reason. A local replay of both jobs in fresh venvs: lint clean, 27 passed, 6 skipped.
- **Tests:** 30 new CPU tests: residual coefficients against float64 (including the stable branch), RoPE against a literal GPT-J rotation, ErgoConfig through AutoConfig and its layer layout, the probe checks, packaging and the version guard. Login node: 96 passed, 29 skipped (was 66 / 29).
- **Next:** node-validate `vllm serve` from an env with the package installed and no `PYTHONPATH`. Then move Aegis's Ergo config to the installed package; ExaForge's config tests assert that `PYTHONPATH` ends in `/plugin`, so they change with it.

## 2026-12-04: KV capacity measured with resident contexts (job 9159060)
- **Setup:** `eager_cap` / `fp8_cap` variants of `scripts/pbs_serve_probe.sh`. 16 distinct 60K-token prompts, 2048 new tokens each, so all 16 stay resident.
- **Result:** `peak_running` 16, 0 preemptions.
  - **BF16:** peak KV usage **75.8%** → pool ≈ 1.27M tokens ≈ **21 × 60K** (≈10 × 128K) contexts per node, ≈110 KiB/token effective.
  - **FP8:** **38.2%** → ≈ 2.51M tokens ≈ **41 × 60K** (≈20 × 128K), i.e. **1.98×** BF16.
- **Earlier single-request numbers were slightly pessimistic** (5.4% and 3.0% per context → about 18 and 33).
- **Speed:** 16 × (60K prefill + 2048 decode) took 911 s in BF16 and 980 s in FP8, so FP8 KV is slightly slower. A speed and quality comparison is still pending (#17, #6).
- **For swarm sizing (ExaForge #22):** with FP8 KV, a single node keeps about 40 agents' 60K contexts resident. Re-prefilling an evicted context costs about 18 s.

## 2026-12-04: the installed plugin served on a node (job 9159197); review fixes for PR #18
- **Node validation of the package passed.** In job 9159197 (variant `installed` of `pbs_serve_probe.sh`, at 523523d), `vllm serve` ran as `~/.venvs/ergo-plugin/bin/python -m vllm.entrypoints.cli.main serve`, with the package pip-installed and no `PYTHONPATH`:
  - healthy after 410 s;
  - all 14 processes (API server, engine core, 12 workers) logged `vllm-ergo-xpu 0.2.0 registered`;
  - all 12 `probe_api` checks and ExaForge's smoke passed.

  That meets #14's acceptance: in an env with only a pip install, `vllm serve` picks up Ergo.
- **Three Copilot reviews; 13 fixes, one commit each** (table in the PR):
  - **Installed mode is now verified, not assumed.** `scripts/check_plugin.py --installed` resolves symlinks. The imported package and the distribution that provides the entry point must sit in the chosen python's own site-packages, and that distribution's RECORD must list the imported file. Then it runs vLLM's plugin loader. `serve_ergo.sh` refuses to start otherwise. The old string comparison accepted a `.pth` file pointing at a symlink to `plugin/` (reproduced).
  - **PYTHONPATH and launchers.** `node_env.sh` drops only the PYTHONPATH entries that resolve to this checkout's `plugin/`. `node.sh` runs `ERGO_PYTHON`, and the PBS pytest step no longer inherits installed mode.
  - **The job's exit status means something.** `pbs_serve_probe.sh` exits 1 when the tests, a server, `probe_api` or the smoke test failed in any variant, and it refuses a server on its port that is not in the session it started. Before, a dead server still ended in `JOB DONE` with exit 0.
  - **Smaller fixes:**
    - `pytest tests/chat` without vLLM reports skips instead of a traceback;
    - the version warning comes before any vLLM API import;
    - the tests pin the vLLM versions they assume;
    - `bench.py` records the plugin's path, distribution, revision and source;
    - the README states the setuptools >= 77 prerequisite and the new preflight.
- **Learned:**
  - A path string is not provenance. Resolve symlinks, and tie the entry point's distribution to the imported file through its RECORD.
  - pytest loads a directory's conftest at startup when that directory is named on the command line, so a skip raised there crashes. When every selected module skips at import, pytest exits 5 (no tests collected), not 0.
  - The job tests run `pbs_serve_probe.sh` on a login node with stub servers. `pkill` must be stubbed there: the job's straggler sweep matches this user's real vLLM processes.
- **Tests:** login node 121 passed, 29 skipped (99 / 29 before these fixes). CI on a GitHub runner: lint clean, 38 passed and 23 skipped; the installed-mode and job tests need the Aurora module environment.
- **Next:**
  - Run the `installed` variant once at HEAD. The new preflight and the job's exit-status and port-ownership checks (which use `ss` on the node) have run only on a login node.
  - Then move Aegis's Ergo config to the installed package: install it into the conda pack, or keep `PYTHONPATH` on a snapshot in module mode. ExaForge's config test changes with it.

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

## 2026-12-04: a tool-call probe for the swarm's two failures (#20; branch `toolcall-probe`)
- **Why:** in job 9159761, OpenClaude's toy-027 answered with half a call, `{"command":"printf '%s' 'swarm' | rev","description":"Reverse the word swarm"}}`. Codex's toy-009 and toy-024 ran the tool and then ended with no agent message (359 and 122 output tokens). The servers logged nothing, so telling the model from the parser needs raw outputs with their control tokens.
- **Request set** (`scripts/data/toolcall_requests.jsonl`, 6 requests): turn 1 and the turn after one tool result, for OpenClaude 0.1.7 (chat completions), Codex 0.173.0 (Responses) and Claude Code 2.1.335 (Messages).
  - Captured by running each CLI once through `exaforge swarm run`, with the job's own swarm code (`~/wt/exaforge-scale`) and the very item that failed. The endpoint was a recording mock adapted from ExaForge's real-harness mock. It answers turn 1 as vLLM with the ergo parsers would: reasoning, then the call, with the arguments Ergo wrote in toy-027.
  - Converted with vLLM's own code: `construct_input_messages` and `construct_tool_dicts` for Responses, `AnthropicServingMessages._convert_anthropic_to_openai_request` for Messages. The workdir paths in the prompts were renamed to the swarm's.
  - **They render to the failed tasks' own prompts:** openclaude-turn1 is 3170 tokens (toy-027's `input_tokens`) and claude_code-turn1 3310 (toy-005's). codex-turn1 is 4906; toy-028, a single-turn Codex task, had 4912.
  - **What is lost:** Codex request fields with no chat equivalent (`include`, `store`, `prompt_cache_key`, `parallel_tool_calls`, item ids). Also, turn 2's history holds a one-sentence stand-in reasoning where Ergo's was about 300 tokens: the swarm counted 10192 prompt tokens over toy-009's two turns, 9906 here.
- **Sampling, the issue's question:** none of the three CLIs sends temperature or top_p, so `generation_config.json` applies: 1.0 and 0.99. They send only output limits: OpenClaude `max_completion_tokens` 32000, Claude Code `max_tokens` 32000 with effort high, Codex nothing. Thinking stays on for all three. Whether the rates depend on sampling is a second run with `--temperature` or `--top-p`.
- **`scripts/toolcall_probe.py`:**
  - `run` (stdlib) renders each request with `/tokenize`, which uses the chat renderer. It then samples `/v1/completions` on those ids with `skip_special_tokens: false` and `return_token_ids`, both checked in the 0.26 source.
  - Samples run `--parallel` at a time, interleaved, and a `--time-budget` stops new ones. Each line is written as soon as it is known.
  - `--ctrl-logprobs` (`logprob_token_ids`) is off by default: logprobs have not run on the XPU server yet, and a crash there would cost the capture.
  - `classify` classes each output from its token ids alone. It replays the output through the server's real composition: vLLM's `SlowIncrementalDetokenizer` makes the deltas, and `ParserManager`'s DelegatingParser parses them. The replay runs one token per delta, in merged deltas of 2, 3, 5 and 8 tokens (a busy server merges them in `RequestOutputCollector`), non-streaming, as Responses' final parse with the streamed parser, and through ErgoParser alone. It reports what each path lost and what each agent received.
- **Findings on CPU** (synthetic outputs in the real tokenizer's ids):
  - **toy-027 reproduced byte for byte.** `<ctrl3>{"name":"Bash","arguments":<ctrl2>{"command":...}}<ctrl4><ctrl100>` is 31 tokens, the task's `output_tokens` exactly. The stream gives reasoning `<ctrl3>{"name":"Bash","arguments":` and content equal to OpenClaude's answer.
    - The canonical tokenization merges `":{"` into one token, so the model wrote `":` and `{"` around `<ctrl2>`, which the count also needs.
    - Reading: the model opened the call while still reasoning and closed reasoning inside the call body. The parser follows its transitions: a `<ctrl3>` in reasoning starts no call (the server keeps it as text in reasoning), and a `<ctrl4>` in content is dropped, so no call is made.
  - **The server leaks control-token text where ErgoParser alone does not.** The server's DelegatingParser runs the reasoning adapter with `skip_tool_parsing`, which keeps control tokens as text:
    - `<ctrl3>` and `<ctrl4>` inside reasoning stay in `reasoning`.
    - When a streamed turn ends in reasoning, `<ctrl100>` is appended to its reasoning.
    - Non-streaming, and in `response.completed`, a stray `<ctrl4>` or `<ctrl0>` in content stays in `content`. The cause: when the tool pass finds no call, the delegating parser returns the reasoning pass's content.
  - **Merged deltas misplace reopened reasoning.** Say one delta holds `<ctrl2>` and then `<ctrl1>`. The handoff passes the tool adapter the reasoning pass's content text, without the `<ctrl1>` it consumed, but with all the delta's ids. The scanner defers that anchor, and the rest is misplaced: `r<ctrl2>a<ctrl1>more<ctrl2>b` gives content `amore<ctrl2>b` instead of reasoning `rmore` and content `ab`.
  - **A call body that is not JSON** streams as the call with empty arguments. Non-streaming, its arguments are the whole raw body.
  - **A turn without `<ctrl2>`** gives reasoning only on every path, which is Codex's "no last agent message". The Codex CLI never showed the reasoning, so only node data can say whether this caused toy-009 and toy-024.
  - **Strict xfails:** these bugs are 10 strict xfails in `tests/chat/test_toolcall_classify.py`. The parser is unchanged on this branch.
  - **Side findings:**
    - `ErgoTokenizer.get_vocab()` copies 262K entries, 8.4 ms on a login node. One server parser costs 19.3 ms, and a streamed chat request builds two: about 40 ms of synchronous API-server CPU per request.
    - Responses usage reports `reasoning_tokens` 0, as Codex showed. vLLM counts the tokens between `<ctrl1>` and `<ctrl2>` in the output, but Ergo's `<ctrl1>` is in the prompt.
- **`pbs_serve_probe.sh` variant `toolcall`:**
  - Serves eagerly at the swarm's 65536 tokens, samples up to `TOOLCALL_N` (500) per request, 64 at a time, for at most `TOOLCALL_BUDGET` (720) s, then classifies.
  - It is self-contained: one step line, one function and one case line, placed away from the lines that `quality-probes` changes.
- **Tests:** 51 new.
  - 26 stdlib tests run in CI: one per class with the real control ids, the judge, `run` against a stub, and the request set.
  - 23 in `tests/chat`: the classes replayed on the real tokenizer, the toy-027 reproduction, the 10 xfails, `run` then `classify` through the CLI, and the request set through `TokenizeChatRequest`.
  - 2 job tests: a failed probe fails the variant, and an end-to-end run against a fake Ergo.
- **Budget for `VARIANTS=toolcall,TESTS=0,AGENTS=0`** (estimated, about 25 min):
  - Cold start: 9–10 min.
  - Capture: at most 12 min. With the swarm's 30–100-token turns at about 300 tok/s aggregate, 3000 samples may finish sooner.
  - Classification: about 0.05 s per output, 2–3 min for 3000.
  - Stop: about 1.5 min.
- **Next:**
  - Run it on a debug node.
  - Read the class rates, per harness and turn, and the control-token examples.
  - Then decide between a parser fix and a tolerant recovery. If `<ctrl3>` in reasoning ends reasoning and starts a call, the call must also drop a `<ctrl2>` that falls inside its body, which toy-027 had.

## 2026-12-04: the #20 parser fixes, checked on job 9160006's 2,137 outputs (branch `parser-fixes`)
- **Why:** the probe (above) found parser bugs on synthetic outputs. Job 9160006 then sampled 2,137 real outputs of its six requests at 1.0 / 0.99: 1,007 calls, 1,123 answers and 7 malformed outputs.
  - **5 turns that never closed reasoning,** 1.4% of Codex's answer turns. Each is the answer itself, written without the empty `<ctrl1><ctrl2>` block that well-formed answers open with. This is Codex's "no last agent message".
  - **1 call without `<ctrl3>`,** and without its name too: `{"command":...}<ctrl4>`.
  - **1 body missing a quote:** `{"name":"exec_command",arguments":...}`.
  - **0 of toy-027's shape.**
- **Where the fixes live:** the server composes two ErgoParser adapters with vLLM's DelegatingParser. The reasoning adapter parses until reasoning ends and the tool adapter parses the rest. The fixes make that composition give what ErgoParser alone gives. They are all in the plugin (`parser.py`, `tokenizer.py`) and patch no vLLM code; where vLLM forces a behaviour, the plugin works around it.
- **Commits**, each with its tests (both suites run before each):
  1. **Pin well-formed turns** (`tests/chat/data/parser_golden.json`): 53 turns × 9 paths, made with the unchanged parser. It holds the tests/chat corpus and seeded synthetic turns: thinking on and off, 0–3 calls, `<ctrl100>`/`<eos>`/max_tokens, tool_choice none.
  2. **No control-token text in reasoning or content** (7 strict xfails pass).
     - Streaming: the engine ignores `skip_tool_parsing` while reasoning.
     - Non-streaming: the reasoning pass parses with the whole grammar and hands the tool pass the content plus only the calls it found, as `<ctrl3>{body}<ctrl4>`.
  3. **Merged deltas parse as single tokens** (2 strict xfails pass). The streaming reasoning pass hands the tool pass the raw rest of the delta, and `extract_content_ids` gives the ids after the *first* `<ctrl2>`, so text and ids match. Two vLLM behaviours forced workarounds:
     - **One pass's reasoning is kept, not both:** in the handoff delta the DelegatingParser keeps only one pass's reasoning (`r<ctrl2>a<ctrl1>more` lost `r`). The tool adapter now holds its first delta's reasoning for one delta.
     - **Text after a call:** 0.26's `_events_to_delta` put text deferred after a call before the delta's earlier text (main fixed that), and never sent what was left after the last delta. Content after a call was lost non-streaming.

     The property test (`test_parser_splits.py`, hypothesis) draws free and turn-shaped outputs and requires that each give the same result through all of these, on the server and on ErgoParser alone:
     - any random split into deltas;
     - one token per delta;
     - one delta for the whole output;
     - non-streaming;
     - Responses' final parse.

     It fails the fix-1 parser from random examples alone. It passes 4,000 derandomized and 10,000 random examples.
  4. **A call body that is JSON but not an object** (`""`, `[...]`, `null`) raised AttributeError out of the engine and failed the request. The random property run found it.
  5. **Construction cost:**
     - The tokenizer builds its vocab, special lists and `max_chars_per_token` once and shares them.
     - Each parser engine is a copy of a prototype built once per tokenizer and config.
     - CPU medians: `get_vocab()` 3.4–4.0 ms → 0.0002 ms, `max_chars_per_token` 8.9 ms → 0.0001 ms, a DelegatingParser 8.8–9.0 → 0.033 ms (about 270×).
     - A streamed chat request builds three DelegatingParsers (serving, the renderer's `adjust_request`, the stream generator), which cost 32–38 ms and now 0.1 ms.
  6. **A turn that never leaves reasoning answers with it.**
     - `ERGO_PARSER_PROMOTE_REASONING`, on by default. Non-streaming (and Responses' `response.completed`) moves the text to `content`. A stream has sent it as reasoning already, so it sends it again as content at the end; holding reasoning back could leave a stream silent for minutes.
     - Not promoted: a turn with content, with a call, or with call markup in its reasoning (that would turn a call's JSON into the answer).
     - Cut by max_tokens counts too: the non-streaming parse has no token ids to tell a stop from a cut.
  7. **`ERGO_PARSER_RECOVER=1`, off by default:** a `<ctrl3>` while reasoning ends reasoning and opens the call, and control tokens inside a body are dropped. toy-027's output comes out as its Bash call on every path; the former strict xfail is a test with the flag on.
  8. **The node corpus as a test** (`tests/chat/data/node_9160006.jsonl.gz`, 1,454 distinct outputs, 80 KB). The test checks that the classes match the node run's, and that each replayed output loses exactly what its class allows. `ERGO_NODE_CORPUS=all` replays all of them.
- **Job 9160006 replayed on CPU, before → after** (`toolcall_probe.py classify`; stream / non-streaming):
  - no_ctrl2: 5 no_answer, with control text in the stream / 5 no_answer → ok / ok.
  - call_no_ctrl3: ok / ctrl_text → ok / ok.
  - bad_json: garbled → garbled.
  - The 2,130 calls and answers: ok → ok.
  - Codex turn 2 got an answer 351 → 356 times of 356. The other requests are unchanged.
  - `ERGO_PARSER_RECOVER=1` gives the same counts: no output had toy-027's shape.
- **Upstream** (vLLM main and transformers main, read on 2026-12-04):
  - **vLLM main's Ergo parser has our transitions,** and its DelegatingParser has the same handoff and the same reasoning merge.
    - By its code, its engine now drops stray `<ctrl0>`, `<ctrl100>` and `<ctrl4>` even under `skip_tool_parsing`, but still keeps a `<ctrl3>` written while reasoning as reasoning text.
    - It recovers neither case.
  - **Upstream prevents both cases at sampling instead.** It serves Ergo with `ErgoStrictThinkingLogitsProcessor`: while reasoning, `<ctrl2>` is the only special id the model may sample, and not as the first token. That rules out toy-027's `<ctrl3>` and a turn that ends inside reasoning. The plugin doesn't port it; promotion and recovery stand in for it.
  - **Other parsers on a missing end marker:** Qwen3, DeepSeek-R1 and gpt-oss leave the turn as reasoning only. NemotronV3 promotes the way commit 6 does, but only when the request asks (`force_nonempty_content`, or thinking off).
  - **transformers:**
    - 5.14.1, the frameworks version, can't load the checkpoint's `response_template` (unknown key `join`).
    - Main parses with it and recovers nothing: control tokens stay as text.
- **Tests:** frameworks 383 passed and 29 skipped; CPU CI 95 passed and 18 skipped (the chat modules skip without vLLM). The 10 strict xfails are now passing tests, and none are left.
- **Not fixed:**
  - Responses usage still reports 0 reasoning tokens.
  - A call body that is not valid JSON streams with empty arguments but parses with its raw body (vLLM's engine). The node's missing-quote body is one.
  - The non-streaming parse reads text only, because the DelegatingParser gives the passes no token ids. Typed `<ctrlN>` text then counts as a control token there: a call in content, dropped in reasoning.
  - Whitespace-only content next to calls is dropped non-streaming only.
  - With `--reasoning-parser ergo` alone (no `--enable-auto-tool-choice`), vLLM passes content after reasoning through raw.
  - A control token inside a call body is argument text unless `ERGO_PARSER_RECOVER=1`.
  - The three vLLM behaviours above, the reasoning merge, the deferred-text order and the last-`<ctrl2>` content ids, are worth reporting upstream.
- **Next:**
  - A 16-endpoint rerun with the defaults: the acceptance check, no leaked calls and no empty answers.
  - Porting the strict-thinking processor would stop both malformed shapes at sampling.

## 2026-12-04: review fixes for PR #27 (branch `parser-fixes`)
Copilot found three bugs in the #20 fixes. Each is fixed by its own commit, and each commit's regression test fails on the commit before it.
- **Promotion ignored what the request asked** (P1).
  - A turn cut by `max_tokens` while reasoning was promoted too.
  - So was a turn whose request had `include_reasoning: false`, which then got its hidden reasoning back as the answer.
  - Promotion now needs the turn to end with `<ctrl100>`/`<eos>` and the request to show reasoning.
  - That needs the token ids non-streaming, but vLLM 0.26's `DelegatingParser.parse` drops the ids the serving code gives it (main's too). So `register()` wraps `ParserManager.get_parser`: with `--reasoning-parser ergo` it returns `ErgoDelegatingParser`, whose `parse()` hands the reasoning adapter the ids. This is upstream's own pattern of model-specific compositions (`KimiK3Parser`), for which 0.26 has no hook.
  - The streaming reasoning pass sees the request only in `get_streaming_fallback_content`, which the DelegatingParser calls just before `finish_streaming`.
  - Job 9160006's 5 `no_ctrl2` turns ended with `<ctrl100>`: still promoted, on every path.
- **Recovery dropped typed text** (P2). With `ERGO_PARSER_RECOVER=1`, a `<ctrl2>` the model typed in an argument was dropped non-streaming. The non-streaming reasoning pass now reads the ids. Any pass without them (the tool pass re-parses text) runs without the recovery's rules.
- **A call named `123` failed the request** (P2), even with `tool_choice: "none"`: vLLM built a `FunctionCall` from it, which raised. A name that is not a string is now no call, and the reasoning pass applies `tool_choice: "none"` before it builds any call.
- **Tests:** frameworks 393 passed, 29 skipped; CPU CI 95 passed, 18 skipped. The node corpus replays clean in full (`ERGO_NODE_CORPUS=all`).

## 2026-12-04: strict thinking, ported from upstream vLLM (#20; branch `strict-thinking`)
- **Why:** the parser fixes repair #20's malformed outputs after the fact: a turn that ends inside reasoning, and a call opened while reasoning. Upstream vLLM prevents both at sampling. It serves Ergo with `ErgoStrictThinkingLogitsProcessor` (PR #71117), which the plugin had not ported.
- **Upstream's rule:**
  - A request reasons while its prompt ends with `<ctrl1>`, until the first `<ctrl2>` it samples. A resumed request's output counts too.
  - While it reasons, every special id but `<ctrl2>` is masked, and `<ctrl2>` too while the block is empty.
  - `ErgoForCausalLMConfig` adds the processor to `model_config.logits_processors` whenever the Ergo tokenizer is in use, so upstream serves Ergo with it always on.
  - It is a Model Runner V2 processor and handles speculative-decoding drafts.
- **The port** (`vllm_ergo_xpu/strict_thinking.py`) uses vLLM 0.26's V1 `LogitsProcessor`, since 0.26 runs Ergo (MoE) on the V1 runner, and the plugin adds it the way upstream does.
  - **Why `apply()` reads the new ids, not `update_state()`:** with async scheduling (on in job 9160006) the last sampled id is a `-1` placeholder until the runner fills it in, just before sampling. Read earlier, the step after `<ctrl2>` would be masked, and `<ctrl2><ctrl3>` impossible.
  - **Why `logits_processors` and not an entry point:** the runner fills placeholders in only when a processor is listed in `model_config.logits_processors`.
  - **Cost per decode step:** nothing without a reasoning request. Otherwise it reads each one's new ids and does one `index_put_` over its 104 special ids, on index tensors rebuilt only when the rows change.
  - **Off where vLLM 0.26 wouldn't run it,** with a warning: speculative decoding (refuses to start with a custom processor) and the V2 runner (would ignore it).
  - **The switch:** `ERGO_STRICT_THINKING`, on by default; `serve_ergo.sh` exports it.
- **With it on, the parser fallbacks never fire:** the promotion needs the end token, which can't be sampled while reasoning, and the recovery never sees a `<ctrl3>` there. The parser fixes still cover a server with it off.
- **What it changes beyond #20:** 508 of job 9160006's 2,137 outputs (507 answers, one call) closed an empty reasoning block with `<ctrl2>` as their first token. Strict thinking makes them write at least one reasoning token first, which fits the model card's "Ergo always reasons". The node run should show what it does to length and answers.
- **Node check:** `qsub -A <project> -v VARIANTS=toolcall,TESTS=0,AGENTS=0 scripts/pbs_serve_probe.sh` (about 25 min) serves with it.
  - `VARIANTS="toolcall toolcall_nostrict"` adds job 9160006's server for a same-node comparison (about 45 min).
  - Expect `no_ctrl2` and `ctrl3_in_reasoning` to be 0. Watch `truncated` and `finish length` (`max_tokens` 2048) for reasoning that won't stop, and the mean new tokens.
- **Tests:** frameworks 412 passed, 29 skipped; CPU CI 96 passed, 19 skipped.
  - The rule on synthetic logits and histories, and vLLM's own `InputBatch` and `Sampler` on CPU, with and without async placeholders.
  - The config hook, and the real `ModelConfig` of `test_llm_chat`.
  - The `toolcall_nostrict` variant.
- **Recommendation:** keep it on, as upstream serves Ergo, unless the node run shows reasoning running into `max_tokens`.
