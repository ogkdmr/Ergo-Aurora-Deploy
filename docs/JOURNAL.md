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

## 2026-12-04: needle and numerical-agreement probes (#7, #17, #6; branch `quality-probes`)
- **Why:** FP8 KV doubles capacity (job 9159060), but nothing has checked that it keeps long-context retrieval or the model's numbers. #7 also still wants needles at 32K/128K and the 16K prefill row.
- **`scripts/needle_probe.py`** (stdlib): a grid of prompt lengths × needle depths, one streamed chat request at a time, thinking off.
  - Each request hides "the secret code for <random name> is <6-digit code>" in its own filler and asks for it at the end. The answer is read from `content`; the row passes when the code is the only 6-digit number in it.
  - The filler is fitted to the target with the server's `/tokenize`, which renders messages through the same `online_renderer.preprocess_chat` as chat completions. It takes 4–5 calls and lands within 10 tokens of the target (login node, real tokenizer: 13.1 tokens per sentence, 126–130-token frame).
  - Lengths over `max_model_len` (from `/v1/models`) are skipped with a note. Rows record TTFT, the first streamed chunk, which vLLM sends only after the first token.
- **`scripts/quality_probe.py`** (stdlib), the #6 method: `run` decodes 24 fixed prompts (`scripts/data/quality_prompts.jsonl`) greedily and saves token ids, logprobs and the top-5 alternatives. `compare` reports the first divergence, agreement, exact matches, |Δlogprob| on the shared prefix, each flip's swing, and a verdict.
  - The prompt set covers code, math, prose and tool calls (including a tool result to continue from). Its four long prompts, of 2.5K–7.8K tokens, are snapshots of this repo's README, journal and probe scripts, plus a seeded synthetic CSV.
- **Design choices:**
  - *Route:* chat completions with `logprobs`, `top_logprobs`, `return_token_ids` and `return_tokens_as_token_ids`, all in vLLM 0.26. `/v1/completions` on the rendered prompt would need the ids from `/tokenize` first, because Ergo's CONTROL framing never comes out of text. The chat route returns the prompt ids, so `compare` can check that both runs saw the same prompt, and its logprobs cover every output token before the parsers touch the text.
  - *`cache_salt` per request:* vLLM hashes it into the first block, so no request reads another's KV. A TTFT is then a full prefill, and a rerun on the same server is a real rerun. That rerun is the noise floor, which the verdict needs because greedy decoding here is not reproducible (2026-12-03).
  - *The swing of a flip is A's gap plus B's gap,* not the smaller of the two: A at a near-tie (0.3) while B prefers the other token by 2.0 is a 2.3-nat move. This is the same kind of delta as |Δlogprob|, over two tokens. A token outside a run's top-k gives a lower bound.
  - *`bench.py` is an offline `LLM()`:* it loads the model itself and cannot share the node with a server, so a 16K row from it would cost a third model load. The `prefill` step measures TTFT at bench.py's 2K/8K/16K through the endpoint instead.
- **`pbs_serve_probe.sh`:**
  - Variants `quality_bf16`, `quality_fp8` and `quality_torch` (`ERGO_TRITON=0`); `quality` is the first two. Each serves at `ERGO_MAX_MODEL_LEN` 131072 by default.
  - Steps: `prefill`, `quality` (twice on the baseline, for the noise floor), then `needle`. Quality runs before the needle grid, so a 128K request that kills the server cannot cost the comparison.
  - The server's per-variant env goes through `env $VENV`, so the 131072 default and the torch switch do not leak into later variants.
- **Tests:** 54 new.
  - 27 needle-probe tests: grid parsing, depth placement, distinct filler, grading, the fit, skips, TTFT and exit codes, against a fake streaming vLLM.
  - 20 quality-probe tests: divergence, agreement, Δlogprob, swing, verdicts, `run`/`compare` against a fake with deterministic logprobs.
  - 3 prompt-set tests, one with the real renderer.
  - 4 job tests: `VARIANTS=quality` end to end with the real probes against a fake Ergo, setting isolation, failures.
- **Budget for `VARIANTS=quality,AGENTS=0`:** BF16 start 7–10 min (411–451 s in jobs 9159060 and 9159394), FP8 start 2–3 min warm (120–141 s), pytest ~1 min. Per server: prefill rows <1 min, a quality run ~4–5 min (BF16 twice), the needle grid ~3–5 min (three 128K prefills of an estimated 40–90 s each). That is 35–45 min, ~50 at worst.
- **Next:**
  - Run it on a debug node.
  - Set the verdict limits from the measured noise floor; the defaults, 0.05 nats mean |Δlogprob| and a 0.5-nat swing, are guesses.
  - Run `quality_torch` with `QUALITY_BASE` pointing at that job's BF16 run.
  - Put the results in the README and in #7, #17 and #6.

## 2026-12-04: first quality run: needles to 128K, BF16 vs FP8 KV, and NaN logprobs (job 9159870)
- **The run:** `VARIANTS=quality,AGENTS=0`, 38m48s. Two fresh servers, BF16 KV then FP8 KV, each at `ERGO_MAX_MODEL_LEN=131072`. Each was healthy after 511 s and 440 s respectively. The CPU tests on the node: 228 passed.
- **Needles: 9/9 on both servers** (8K, 32K and 128K × depths 0.1, 0.5 and 0.9), with 0 prefix-cache hits and 0 preemptions.
- **Prefill TTFT on BF16:**

  | Tokens | TTFT |
  |---|---|
  | 2K | 1.55 s |
  | 8K | 3.23 s |
  | 16K | 5.24 s |
  | 32K | 9.5 s |
  | 128K | 38.4 s |

  That's flat at ~3.3K tok/s from 16K up. FP8 KV is 1–11% slower; at 128K it takes 42.8 s.
- **Quality, FP8 vs BF16:** mean |Δlogprob| 0.0173 against a BF16 noise floor of 0.0135; exact 6/22 against the floor's 9/22. **CONSISTENT.**
- **The noise floor itself is high:** BF16 vs its own rerun gave only 9/22 exact, with 8 wide flips. That's either MoE routing amplifying reduction-order noise, or the corruption below. See #6.
- **NaN logprobs:**
  - The first BF16 quality run had 2/24 prompts (`code_rust`, `code_shell`) fail with HTTP 400 `Out of range float values are not JSON compliant: nan`.
  - The rerun on the same server passed both, and the FP8 server had none.
  - Not deterministic, so it is being hunted with opt-in finite checks (branch `nan-hunt`). The job's exit 1 comes from those two errors.
- **Issue comments:** #7, #17 and #6.

## 2026-12-04: where the NaN logprobs come from (#20; branch `nan-hunt`)
- **Evidence:** job 9159870's first BF16 quality run (the entry above). Its two NaN failures came on a fresh server that had served only the three prefill rows; the requests ran one at a time, at 128 tokens, with `logprobs` and `top_logprobs: 5`. vLLM had a NaN logprob to serialize, so some step's logits held a NaN; the rerun and the FP8 server had none.
  - What the hunt adds from that server's log: vLLM ran with async scheduling, FlashAttention 2 and 64-token KV blocks.
  - The rerun's drift is part of the evidence too. Only 9 of 22 outputs were identical, 8 of 13 flips were wider than 0.5 nats, and |Δlogprob| reached 0.47 on shared prefixes: finite corruption from the same bug would look like this. Issue #20 has two more symptoms that may be the same bug: a tool call that leaked as text, and missing answers.
  - Ruled out: garbage in fresh KV blocks (vLLM allocates the cache with `torch.zeros`).
- **Method: `ERGO_NAN_CHECK=1`** (`plugin/vllm_ergo_xpu/nan_check.py`).
  - **Off,** it costs nothing. The switch is read once at import, and every call site in `model.py` and `moe.py` is an `if nan_check.ENABLED:` guard, so the forward pass runs the same kernels in the same order. A CPU test makes `torch.isfinite` raise and runs the instrumented MoE, attention and decoder layer with the flag off.
  - **On,** `torch.isfinite(...).all()` runs at every stage boundary of every layer, each with a host sync, so the server must be eager:
    - per stage: `embed` or `pp_input`, `attention_norm`, `final_norm`, `logits`;
    - attention: `attn.qkv`, `attn.qk_norm_rope`, `attn.core`, `attn.wo`;
    - the residual stream: `residual_norm.attn`, `residual_norm.ffn`;
    - layer 0: `mlp.up`, `mlp.down`;
    - the MoE: `moe.shared_up`, `moe.shared_down`, `moe.router_logits`, `moe.route` (weights finite, ids in range and distinct), `moe.remap`, `moe.gemm1`, `moe.act`, `moe.gemm2`, `moe.expert_norm` (torch path only), `moe.expert_norm_gather`, and `moe.routed_allreduce` (compared with this rank's partial sum).
  - **Reports.** The first failing site of a forward pass is logged at ERROR, once per (layer, site), on lines that start with `ERGO_NAN #<n>`:
    - where: the layer, PP and TP rank, site and shapes;
    - what: the non-finite count (NaN vs inf), the first rows with their column range (a lost GEMM tile shows as a block), and the tokens with their positions;
    - at MoE sites: each token's `topk_ids`, weights, local experts and `unperm_to_perm` row, the permuted row's expert segment, and `rows_per_expert` (sum, min, max);
    - then the inputs are checked ("NaN first appears at <site>: its inputs are finite", or "came from upstream");
    - and the site is rerun on the same inputs ("did not reproduce (nondeterministic kernel)" or "deterministic from these inputs"). Attention also scans the layer's KV cache.
  - **After a report,** checks stop for the rest of that pass. A later failure at a reported site is one WARNING line, capped per kind. Past the cap, failures are tallied in a line with their count, forward passes and time range (PR #25 review), so nan_probe can still match NaN responses; it calls an unmatched one after a cap inconclusive.
  - **`ERGO_NAN_REPLAY=1`** reruns every local kernel and compares the two outputs bit for bit; a third run says which one was odd. The collectives are never rerun: a rerun on one rank would hang the others. Neither is the attention op (PR #25 review): it writes the KV cache, so a rerun would overwrite the write under test, and an attention report scans the cache before anything reruns. **`ERGO_NAN_DUMP=<dir>`** saves a small `.pt` per report.
- **The permuted layout,** from vllm_xpu_kernels 0.1.11.2.dev0+ga692986 (frameworks/2026.1.0):
  - **The `_use_ref` path** (`moe_utils.ref_fused_moe`) runs the same `remap_hidden_states`, then loops over the local experts in order on rows `[offset, offset + rows_per_expert[e])`.
  - **`csrc/moe/remap_hidden_states.cpp` at a692986** has two kernels.
    - The first runs one work item per route. It counts per local expert with work-group atomics in SLM, takes each group's base with a device-scope `fetch_add` on `rows_per_expert`, and writes the route's index within its expert, or -1 for an expert another rank owns.
    - The second runs one work group per token. An SLM prefix sum gives the segment starts; it writes `start + index` back and copies the token's state to that row.
  - **Cross-checks:** the kernel's test reference assigns `prefix[e] + offset`, and `moe_gather` skips -1.
  - **So** remap writes rows `[0, total)`, total = sum(rows_per_expert) = the number of local routes. Expert e sits on `[start_e, start_e + rows_per_expert[e])`. Inside a segment the order is the atomics', which is nondeterministic but harmless to row-wise GEMMs. The grouped GEMMs write the same rows (the xe2 kernel walks the experts by `rows_per_expert`), and rows `[total, T·K)` stay `torch.empty` garbage.
  - **What is checked:** only rows `[0, total)`. `validate_remap` checks that each local route has its own row inside its expert's segment, every row in `[0, total)` is hit once, `rows_per_expert` matches the routes, and non-local routes are -1; each row is also compared bit for bit with its token's state. A duplicate row is what a remap race would leave.
- **Hazards found by reading the code, not yet observed:**
  - **The xe2 grouped GEMM's tile counter can lose tiles** (PVC takes this path: `csrc/utils.h:73-79`).
    - It hands out tiles from a ticket counter that `grouped_gemm_xe2_interface.hpp:225-226` allocates with `at::empty`. Work group 0 resets it with a relaxed store at kernel start (`grouped_gemm_xe2.hpp:106-113`), and every group `atomicAdd`s it after its first tile (`:208-213`); nothing orders the two.
    - A group that draws before the reset lands gets a stale ticket. After the reset it can draw a tile of an expert earlier than the one it has moved to. It then computes that tile at a negative `m_coord` in the wrong expert (`:172-174`), and nobody computes the real one. Those rows of `gemm1_out`/`gemm2_out` keep their garbage, finite or NaN, at random.
    - `moe.gemm1`/`moe.gemm2` would report it: inputs finite, and the replay disagrees. Upstream fix: zero the counter on the host and drop the in-kernel reset.
  - **`remap_hidden_states.cpp:196-244`:** every work item reads the in-place `joint_inclusive_scan`'s result with no barrier after the scan, so it relies on the scan's own synchronization. Low confidence; `validate_remap` would show `wrong_segment`.
  - **vLLM's PP send** (`distributed/parallel_state.py:1049-1050`) calls `record_stream` only for CUDA tensors, and the send is non-blocking (`v1/worker/gpu_worker.py:1169`, waited on at the next step). On XPU, the residual's memory could be reused before XCCL has read it; `pp_input` would show it.
  - **The XPU `relu2_no_mul` maps NaN to 0** (`activation.cpp`: `f > 0 ? f : 0`), while the torch path's `relu2` propagates it. A NaN from GEMM1 can vanish at `moe.act`, which is why the two are checked separately.
  - **Async scheduling** (on in that job) copies logprobs to the host asynchronously. A NaN response that no report covers points past the logits.
- **`scripts/nan_probe.py`** (stdlib):
  - `run` sends the prompt set in passes `c<C>x<R>`: C requests in flight, R repetitions. Each request is quality_probe's: greedy, logprobs and top-5, its own `cache_salt`. It counts the NaN 400s per prompt, repetition and pass (and a NaN logprob inside a 200 response, which `quality_probe.parse_choice` now rejects), and logs every request as a JSONL row with its start and end. `--deadline-s` stops new requests.
  - `reports` parses the server log's `ERGO_NAN` lines: workers with the checks on; each report's worker, layer, site, verdict and replay; sites by count; nondeterministic kernels by site. It also matches each NaN response with the reports logged while it ran.
- **`pbs_serve_probe.sh`:** `nanhunt` = `nanhunt_triton` + `nanhunt_torch` (`ERGO_TRITON=0`).
  - Both servers run with `ERGO_NAN_CHECK=1`, `ERGO_NAN_REPLAY=${NANHUNT_REPLAY:-1}` and `ERGO_NAN_DUMP` in the variant's dir, at 131072 tokens like the failing server.
  - The probe starts right after `/health`: passes `NANHUNT_PASSES` (default `c16x2,c1x1,c24x2,c8x2`) at `NANHUNT_MAX_TOKENS` (96) tokens.
  - Each variant writes `nan.jsonl`, `nan.log`, `nanhunt.txt` (the summary) and `ergo_nan.log` (the raw lines), plus lines in `summary.txt`. NaN responses are findings and do not fail the job.
- **Budget:**
  - Per server: ~8 min to start, then the probe until `NANHUNT_DEADLINE` (780 s) or the server's share of `NANHUNT_BUDGET` (3300 s from the job's start, keeping ~540 s per server still to start and ~210 s each for a drain and a stop). In-flight requests then drain (hard cap 180 s), and the stop takes ≤ 85 s.
  - Two servers: ~8 + 13 + 2 + 1.5 min each, about 50 min; still ≤ 55 with 10-minute starts.
  - Throughput with checks and replays is unknown; eager without checks did 9.4 tok/s per request. Whatever the deadline cuts is counted as skipped, and `NANHUNT_REPLAY=0` buys more requests.
- **Caveat:** each check syncs, which changes timing. A race that needs host-device overlap could hide. If neither a NaN nor a replay mismatch shows, rerun the probe with the checks off, to see whether they hid it.
- **Tests:** 43 new, all on CPU.
  - 24 for nan_check: switches, reports, repeats, skips, replays, dumps, the KV scan, and remap validation on a reference remap (segments shuffled; a duplicate, out-of-range, non-local, wrong-segment and miscounted row).
  - 9 run the instrumented `moe.py` and `model.py` with plain-torch stand-ins for remap, the grouped GEMM and `moe_gather`. With the flag off, the same kernel calls run and `torch.isfinite` is never called. Each of these is reported at the right layer and site: a NaN from GEMM2, a duplicate remap row, a one-off GEMM fault under replay, NaN router logits, a NaN q-norm weight, a NaN from attention, and a NaN residual.
  - 8 for nan_probe, and 2 for the job: two servers with the right env, the NaN counted and matched, and the budget split.
  - Login node, on quality-probes e73e0ee: frameworks python 247 passed, 29 skipped (was 204/29); exaforge-env 136 passed, 16 skipped (was 126/14). Each commit passes ruff and its tests on its own.
- **Run** from a checkout of `nan-hunt`: `qsub -A ModCon -v VARIANTS=nanhunt,TESTS=0,AGENTS=0 scripts/pbs_serve_probe.sh`.
- **Next:** read each variant's `nanhunt.txt`. What the first site would mean:
  - `moe.gemm1`/`moe.gemm2` with finite inputs and a disagreeing replay: the tile counter;
  - a `moe.remap` bookkeeping error: a remap race;
  - `pp_input` while the sending stage's last `residual_norm.ffn` is finite: the PP send;
  - `attn.core` with a clean KV cache: the attention kernel;
  - only on `nanhunt_triton`: a Triton kernel;
  - NaN responses with no report at all: vLLM's sampler or its async output copy.
