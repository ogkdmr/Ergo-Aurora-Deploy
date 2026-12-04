"""Serve Ergo offline on one Aurora node (12 tiles: TP=4 x PP=3) and generate."""
import argparse, os, time

import sentencepiece as spm
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

MODEL = os.environ.get("MODEL", "/lus/flare/projects/ModCon/ogokdemir/models/Ergo")
SYS = ("You are Ergo, a model built by Amazon. You are a helpful agent that is good at "
       "everything. Do not present yourself as a real human being; act as a helpful assistant.")
CTRL0, THINK, END_THINK, EOT = 7, 8, 9, 248

sp = spm.SentencePieceProcessor(model_file=f"{MODEL}/tokenizer.model")


def chat_ids(user: str) -> list[int]:
    """Same token stream as chat_template.jinja with add_generation_prompt."""
    e = lambda s: sp.encode(s, add_bos=False, add_eos=False)
    return (e("System") + [CTRL0] + e(SYS) + [EOT] + e("\nUser") + [CTRL0] + e(user) + [EOT]
            + e("\nAssistant") + [CTRL0, THINK])


def render(ids: list[int]) -> str:
    out, buf = [], []
    for i in ids:
        if sp.is_control(i):
            out.append(sp.decode(buf))
            buf = []
            out.append({END_THINK: "\n</think>\n", EOT: "<|eot|>"}.get(i, f"<{sp.id_to_piece(i)}>"))
        else:
            buf.append(i)
    out.append(sp.decode(buf))
    return "<think>\n" + "".join(out)


PROMPTS = [
    "What is 84 * 3 / 2? Answer briefly.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "Explain in two sentences what a mixture-of-experts language model is.",
    "Who are you, and who built you?",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--pp", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--batch", type=int, default=0, help="extra throughput test batch size")
    ap.add_argument("--chat", action="store_true",
                    help="load the Ergo tokenizer and generate with LLM.chat (default: hand-built token ids)")
    ap.add_argument("--no-thinking", action="store_true", help="with --chat: enable_thinking=False")
    a = ap.parse_args()

    t0 = time.time()
    llm = LLM(
        model=MODEL,
        tensor_parallel_size=a.tp,
        pipeline_parallel_size=a.pp,
        distributed_executor_backend="mp",
        skip_tokenizer_init=not a.chat,
        enforce_eager=True,
        dtype="bfloat16",
        max_model_len=a.max_model_len,
        max_num_batched_tokens=2048,
        max_num_seqs=32,
        gpu_memory_utilization=0.95,
    )
    print(f"### LOAD_TIME {time.time() - t0:.1f}s", flush=True)

    prompts = [TokensPrompt(prompt_token_ids=chat_ids(p)) for p in PROMPTS]
    t0 = time.time()
    if a.chat:
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        from vllm_ergo_xpu.parser import ErgoParser

        # Keep the CONTROL pieces in the text so the parser can split reasoning / content.
        sampling = SamplingParams(temperature=1.0, top_p=0.99, max_tokens=a.max_tokens,
                                  skip_special_tokens=False, seed=0)
        convs = [[{"role": "user", "content": p}] for p in PROMPTS]
        outs = llm.chat(convs, sampling, chat_template_kwargs={"enable_thinking": not a.no_thinking})
        dt = time.time() - t0
        tok = llm.get_tokenizer()
        for p, conv, o in zip(PROMPTS, convs, outs):
            ok = o.prompt_token_ids == chat_ids(p) + ([END_THINK] if a.no_thinking else [])
            parser = ErgoParser(tok)
            parser.adjust_initial_state_from_prompt(o.prompt_token_ids)
            reasoning, content, _ = parser.parse(o.outputs[0].text, ChatCompletionRequest(model="ergo", messages=conv),
                                                 model_output_token_ids=o.outputs[0].token_ids)
            print(f"\n===== PROMPT: {p}\n### CHAT_IDS_MATCH {ok}\n----- reasoning:\n{reasoning}\n"
                  f"----- content:\n{content}\n[finish={o.outputs[0].finish_reason} "
                  f"tokens={len(o.outputs[0].token_ids)}]", flush=True)
    else:
        sampling = SamplingParams(temperature=1.0, top_p=0.99, max_tokens=a.max_tokens,
                                  stop_token_ids=[EOT, 1], detokenize=False, seed=0)
        outs = llm.generate(prompts, sampling)
        dt = time.time() - t0
        for p, o in zip(PROMPTS, outs):
            print(f"\n===== PROMPT: {p}\n{render(list(o.outputs[0].token_ids))}\n"
                  f"[finish={o.outputs[0].finish_reason} tokens={len(o.outputs[0].token_ids)}]", flush=True)
    ntok = sum(len(o.outputs[0].token_ids) for o in outs)
    print(f"### BATCH4 {ntok} tokens in {dt:.1f}s = {ntok / dt:.1f} tok/s aggregate", flush=True)

    # single-stream decode speed
    sp1 = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True, detokenize=False)
    t0 = time.time()
    o = llm.generate([prompts[2]], sp1)[0]
    dt = time.time() - t0
    print(f"### SINGLE {len(o.outputs[0].token_ids)} tokens in {dt:.1f}s = "
          f"{len(o.outputs[0].token_ids) / dt:.2f} tok/s", flush=True)

    if a.batch:
        t0 = time.time()
        outs = llm.generate([prompts[i % 4] for i in range(a.batch)], sp1)
        dt = time.time() - t0
        n = sum(len(o.outputs[0].token_ids) for o in outs)
        print(f"### BATCH{a.batch} {n} tokens in {dt:.1f}s = {n / dt:.1f} tok/s aggregate", flush=True)
