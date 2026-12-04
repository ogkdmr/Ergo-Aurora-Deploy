"""Benchmark + profiling harness for Ergo on one Aurora node (issue #12).

Scenarios (synthetic prompts, greedy, ignore_eos, so every run does identical work):
  decode   batch B in --batches, 128-token prompts, --decode-tokens new tokens
  prefill  1 request, --prefill-lens prompt tokens, 1 new token (TTFT)
  fingerprint  greedy 64 tokens on a fixed chat prompt (detects numerical drift)
  profile  (--profile DIR) torch-profiler trace + per-rank kernel table of a
           short batch-1 decode window

Writes one JSON file (--out) and prints a markdown summary.
Implementation under test is chosen by the plugin's env vars (e.g. ERGO_TRITON).
"""
import argparse, json, os, platform, subprocess, time

import vllm
import vllm_ergo_xpu
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from check_plugin import plugin_provenance
from run_ergo import EOT, MODEL, chat_ids


def synth(n: int, seed: int) -> list[int]:
    # ordinary-text token range, deterministic, no control pieces
    return [1000 + (seed * 7919 + i * 104729) % 200000 for i in range(n)]


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=os.path.dirname(__file__), text=True).strip()
    except Exception:
        return "unknown"


def timed(llm, prompts, sp):
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    return time.perf_counter() - t0, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=os.environ.get("ERGO_BENCH_TAG", "run"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--prefill-lens", default="2048,8192")
    ap.add_argument("--profile", default="", help="absolute dir for torch profiler output")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--pp", type=int, default=3)
    ap.add_argument("--graph-sizes", default="",
                    help="e.g. 1,2,4,8,16,32: capture full XPU graphs for decode batches of "
                         "these sizes (FULL_DECODE_ONLY; needs VLLM_XPU_ENABLE_XPU_GRAPH=1)")
    a = ap.parse_args()

    kw = {}
    if a.profile:
        kw["profiler_config"] = {"profiler": "torch", "torch_profiler_dir": a.profile,
                                 "torch_profiler_with_stack": False,
                                 "torch_profiler_use_gzip": True}
    if a.graph_sizes:
        sizes = [int(x) for x in a.graph_sizes.split(",")]
        kw["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                                    "cudagraph_capture_sizes": sizes}
    t0 = time.perf_counter()
    llm = LLM(model=MODEL, tensor_parallel_size=a.tp, pipeline_parallel_size=a.pp,
              distributed_executor_backend="mp", skip_tokenizer_init=True,
              enforce_eager=not a.graph_sizes, dtype="bfloat16", max_model_len=a.max_model_len,
              max_num_batched_tokens=2048, max_num_seqs=32,
              gpu_memory_utilization=0.95, **kw)
    startup_s = round(time.perf_counter() - t0, 1)  # before the git and plugin-metadata lookups below
    res = {"tag": a.tag, "git": git_sha(), "host": platform.node(), "tp": a.tp, "pp": a.pp,
           "graph_sizes": a.graph_sizes,
           "versions": {"vllm_ergo_xpu": getattr(vllm_ergo_xpu, "__version__", None),  # None: before 0.2.0
                        "vllm": vllm.__version__},
           "plugin": plugin_provenance(),  # path, distribution, revision, source of the plugin code
           "env": {k: v for k, v in os.environ.items()
                   if k.startswith(("ERGO_", "VLLM_XPU_"))},
           "startup_s": startup_s}

    greedy = lambda n: SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True,
                                      detokenize=False)
    # warmup (first calls JIT-compile Triton kernels / allocate)
    timed(llm, [TokensPrompt(prompt_token_ids=synth(a.prompt_len, 0))], greedy(8))

    res["decode"] = []
    for b in [int(x) for x in a.batches.split(",")]:
        prompts = [TokensPrompt(prompt_token_ids=synth(a.prompt_len, s + 1)) for s in range(b)]
        ttft, _ = timed(llm, prompts, greedy(1))
        dt, outs = timed(llm, prompts, greedy(a.decode_tokens))
        n = sum(len(o.outputs[0].token_ids) for o in outs)
        itl = (dt - ttft) / max(a.decode_tokens - 1, 1)
        res["decode"].append({"batch": b, "tokens": n, "wall_s": round(dt, 2),
                              "ttft_s": round(ttft, 3), "itl_ms": round(1e3 * itl, 1),
                              "tok_s_per_req": round(1 / itl, 2),
                              "tok_s_total": round(n / dt, 1)})
        print("DECODE", res["decode"][-1], flush=True)

    res["prefill"] = []
    for L in [int(x) for x in a.prefill_lens.split(",") if x]:
        dt, _ = timed(llm, [TokensPrompt(prompt_token_ids=synth(L, 99))], greedy(1))
        res["prefill"].append({"prompt_len": L, "ttft_s": round(dt, 2),
                               "prefill_tok_s": round(L / dt, 1)})
        print("PREFILL", res["prefill"][-1], flush=True)

    o = llm.generate([TokensPrompt(prompt_token_ids=chat_ids(
        "Write a Python function that checks whether a string is a palindrome."))],
        SamplingParams(temperature=0.0, max_tokens=64, stop_token_ids=[EOT, 1],
                       detokenize=False), use_tqdm=False)[0]
    res["fingerprint"] = list(o.outputs[0].token_ids)

    if a.profile:
        prompts = [TokensPrompt(prompt_token_ids=synth(a.prompt_len, 123))]
        llm.generate(prompts, greedy(1), use_tqdm=False)
        llm.start_profile()
        llm.generate(prompts, greedy(16), use_tqdm=False)
        llm.stop_profile()
        res["profile_dir"] = a.profile
        time.sleep(30)  # workers flush traces asynchronously

    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"\n### {a.tag} (git {res['git']}, startup {res['startup_s']} s)")
    print("| batch | ITL ms | tok/s/req | tok/s total | TTFT s |\n|---|---|---|---|---|")
    for d in res["decode"]:
        print(f"| {d['batch']} | {d['itl_ms']} | {d['tok_s_per_req']} | {d['tok_s_total']} | {d['ttft_s']} |")
    for p in res["prefill"]:
        print(f"prefill {p['prompt_len']}: TTFT {p['ttft_s']} s ({p['prefill_tok_s']} tok/s)")


if __name__ == "__main__":
    main()
