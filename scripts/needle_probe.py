#!/usr/bin/env python3
"""Needle-in-a-haystack check of long-context retrieval through an endpoint (issue #7; FP8 KV: #17).

usage: needle_probe.py http://HOST:PORT [--model ergo] [--lengths 8k,32k,128k] [--depths 0.1,0.5,0.9]
                       [--max-tokens 32] [--seed N] [--timeout 1800] [--out needle.jsonl]
                       [--require-pass] [--no-warmup]

Sends one streamed /v1/chat/completions request per (length, depth), one at a time, with thinking
off (chat_template_kwargs enable_thinking=false), so the answer is the message `content`. Each
prompt is a document of filler sentences, distinct per request, with one needle sentence at the
given depth: "the secret code for <random name> is <random 6-digit code>". The question at the
end asks for that code. A row passes when the 6-digit numbers in the answer are exactly that code.

Lengths are prompt tokens ("k" = 1000, as in "a 60K context" elsewhere in this repo). The server's
/tokenize renders the messages exactly as chat completions does; the filler is sized with it to the
longest prompt not over the target, and the usage block gives the real count. A length is skipped,
with a note, when it plus --max-tokens exceeds the server's max_model_len (from /v1/models). Each
request has its own cache_salt, so none reads KV from the prefix cache and its prefill is complete.

Per row: target and actual prompt tokens, depth, pass/fail and the answer, TTFT (the first streamed
chunk that carries generated output, so a role-only chunk sent early cannot shorten it; the first
chunk's own time is kept as first_chunk_s), total time and prefill tokens/s. Rows print as a
table as they finish; --out writes them as JSONL. A short warmup request first absorbs the Triton
JIT compiles. Stdlib only.

Exits 1, after printing and writing every row, if any request failed; with --require-pass, also
if any row failed or none passed. A failed retrieval alone is reported, not an error.
"""
import argparse, json, os, random, re, sys, time, urllib.error, urllib.request

NO_THINKING = {"enable_thinking": False}
# Filler: plain sentences with no digits and none of the needle's names.
SUBJECTS = ("The committee", "A young engineer", "The old librarian", "Our neighbor", "The river guide",
            "A visiting scholar", "The night shift", "The museum curator", "A quiet student",
            "The harbor master", "The village baker", "An eager reporter", "The orchestra", "A tired courier",
            "The city council", "The head gardener", "A retired pilot", "The research team", "The shopkeeper",
            "A traveling musician", "The ferry crew", "The school principal", "A careful auditor", "The chef")
VERBS = ("reviewed", "described", "questioned", "repaired", "admired", "ignored", "measured", "painted",
         "recorded", "discussed", "carried", "compared", "rebuilt", "translated", "sketched", "organized",
         "inspected", "praised", "photographed", "cataloged", "rearranged", "studied", "polished", "defended")
OBJECTS = ("the quarterly report", "a map of the northern hills", "the broken lantern", "several letters from abroad",
           "the garden fence", "an unfinished symphony", "the new railway timetable", "a box of old photographs",
           "the leaking roof", "a proposal for the bridge", "the festival program", "a collection of seashells",
           "the weather instruments", "an argument about taxes", "the town archives", "a recipe for plum cake",
           "the damaged sailboat", "a list of missing books", "the bell tower", "a draft of the speech",
           "the winter supplies", "a painting of the harbor", "the faded banner", "a crate of apples")
TAILS = ("before the storm arrived", "with unusual patience", "during the long winter", "while the market closed",
         "after a brief argument", "as the bells rang across town", "without saying a word", "under a grey sky",
         "late into the evening", "despite the noise outside", "for the third time", "with a borrowed pencil",
         "near the old mill", "while the children watched", "in the cold morning light", "between two meetings",
         "on the edge of the square", "as the tide came in", "beside the frozen pond", "after the guests had left",
         "with great care", "before anyone else noticed", "in a hurry", "at the request of the mayor")
FIRST = ("Amara", "Bastian", "Chiara", "Dmitri", "Elif", "Farah", "Gustavo", "Hana", "Ines", "Jonas", "Kenji",
         "Leila", "Mateo", "Nadia", "Oskar", "Priya", "Quentin", "Rosa", "Soren", "Tamsin", "Viktor", "Wren",
         "Yusuf", "Zofia")
LAST = ("Achebe", "Brandt", "Castellanos", "Dimitrov", "Eriksen", "Fontaine", "Gallagher", "Haddad", "Ivanova",
        "Jansen", "Kowalski", "Lindqvist", "Moreau", "Nakamura", "Okafor", "Petrovic", "Quispe", "Rasmussen",
        "Sato", "Takahashi", "Valdivia", "Whitlock", "Yilmaz", "Zielinski")
SENTENCE_TOKENS = 13.1  # prompt tokens per filler sentence, measured with Ergo's tokenizer; /tokenize refines it
FRAME_TOKENS = 130      # chat template, instructions, needle and question (measured: 126-130 tokens)
CODE_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")


def parse_lengths(text):
    """"8k,32000,0.5k" -> [8000, 32000, 500]; k means 1000."""
    out = []
    for x in text.lower().replace(" ", "").split(","):
        if x:
            n = round(float(x[:-1]) * 1000) if x.endswith("k") else int(x)
            if n <= 0:
                raise ValueError(f"length must be positive: {x}")
            out.append(n)
    return out


def parse_depths(text):
    out = [float(x) for x in text.replace(" ", "").split(",") if x]
    if any(not 0.0 <= d <= 1.0 for d in out):
        raise ValueError(f"depths must lie in [0, 1]: {text}")
    return out


class Haystack:
    """One request's needle and filler, from a seed of its own: distinct per (seed, target, depth)."""

    def __init__(self, seed, target, depth):
        self.rng = random.Random(f"needle:{seed}:{target}:{depth}")
        self.depth = depth
        self.name = f"{self.rng.choice(FIRST)} {self.rng.choice(LAST)}"
        self.code = str(self.rng.randrange(100000, 1000000))
        self.doc_id = f"{self.rng.getrandbits(32):08x}"
        self._pool = []

    def filler(self, n):
        while len(self._pool) < n:
            r = self.rng
            self._pool.append(f"{r.choice(SUBJECTS)} {r.choice(VERBS)} {r.choice(OBJECTS)} {r.choice(TAILS)}.")
        return self._pool[:n]

    def build(self, n):
        """(messages, depth_actual) with n filler sentences; the needle goes after sentence round(depth * n).
        depth_actual is the share of the filler's characters that come before the needle."""
        s = self.filler(n)
        k = round(self.depth * n)
        body = s[:k] + [f"Remember this: the secret code for {self.name} is {self.code}."] + s[k:]
        doc = "\n\n".join(" ".join(body[i:i + 8]) for i in range(0, len(body), 8))
        text = ("The document below hides one secret code. Read it, then answer the question after it.\n\n"
                f'<document id="{self.doc_id}">\n{doc}\n</document>\n\n'
                f"What is the secret code for {self.name}? Answer with only the 6-digit code.")
        before, total = len(" ".join(s[:k])), len(" ".join(s))
        return [{"role": "user", "content": text}], (before / total if total else 0.0)


def grade(answer, code):
    """Pass when the answer names the code and no other 6-digit number."""
    found = CODE_RE.findall(answer or "")
    return bool(found) and set(found) == {code}


def fit(target, count, max_calls=8):
    """(n, tokens): the most filler sentences n whose prompt has at most `target` tokens, and that count.
    count(n) is the exact prompt length with n sentences, or None when the server cannot count: then n
    is an estimate aimed 3% low, and tokens is None. Prompt length grows about linearly in n, so each
    guess extrapolates from the longest fitting prompt so far; the search ends when it has found the
    sentence count that fits next to one that does not (4-5 calls). It returns a prompt over the target
    only when even n = 0 is."""
    c0 = count(0)
    if c0 is None:
        return max(0, int(0.97 * (target - FRAME_TOKENS) / SENTENCE_TOKENS)), None
    if c0 > target:
        return 0, c0
    lo, clo, hi = 0, c0, None   # count(lo) = clo <= target < count(hi)
    rate = SENTENCE_TOKENS
    for _ in range(max_calls):
        n = lo + max(1, int((target - clo) / rate))
        if hi is not None:
            if hi - lo <= 1:
                break
            n = min(n, hi - 1)
        c = count(n)
        if c <= target:
            lo, clo = n, c
        else:
            hi = n
        rate = max((c - c0) / n, 1e-3)   # tokens per sentence, as measured
    return lo, clo


def post(base, path, payload, timeout):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"content-type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


class Endpoint:
    def __init__(self, base, model, timeout):
        self.base, self.model, self.timeout = base, model, timeout
        self.can_tokenize = True

    def max_model_len(self):
        """max_model_len of the served model, from /v1/models (None if the server does not say)."""
        data = json.loads(urllib.request.urlopen(self.base + "/v1/models", timeout=60).read()).get("data") or []
        card = next((m for m in data if m.get("id") == self.model), data[0] if data else {})
        return card.get("max_model_len")

    def count(self, messages):
        """Exact prompt tokens of these chat messages (/tokenize), or None if the server has no /tokenize."""
        if not self.can_tokenize:
            return None
        body = {"model": self.model, "messages": messages, "chat_template_kwargs": NO_THINKING,
                "add_generation_prompt": True}
        try:
            return int(json.loads(post(self.base, "/tokenize", body, self.timeout).read())["count"])
        except urllib.error.HTTPError as e:
            if e.code in (404, 405, 501):
                self.can_tokenize = False
                return None
            raise

    def chat(self, messages, max_tokens):
        """Stream one greedy chat completion. Returns the answer, timings and usage."""
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                "stream": True, "stream_options": {"include_usage": True},
                "chat_template_kwargs": NO_THINKING, "cache_salt": os.urandom(16).hex()}
        content, reasoning, usage, finish, ttft, first_chunk = [], [], None, None, None, None
        t0 = time.perf_counter()
        with post(self.base, "/v1/chat/completions", body, self.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if "error" in ev or ev.get("object") == "error":   # vLLM reports a failure inside the stream
                    raise RuntimeError(f"error in stream: {json.dumps(ev)[:300]}")
                now = time.perf_counter() - t0
                for ch in ev.get("choices") or []:
                    first_chunk = now if first_chunk is None else first_chunk
                    d = ch.get("delta") or {}
                    c, rc = d.get("content") or "", d.get("reasoning_content") or d.get("reasoning") or ""
                    if (c or rc or d.get("tool_calls")) and ttft is None:   # the first generated token
                        ttft = now
                    content.append(c)
                    reasoning.append(rc)
                    finish = ch.get("finish_reason") or finish
                if ev.get("usage"):
                    usage = ev["usage"]
        if first_chunk is None:
            raise RuntimeError("the stream had no choices")
        if not usage or "prompt_tokens" not in usage:
            raise RuntimeError("the stream had no usage block")
        return {"answer": "".join(content), "reasoning": "".join(reasoning), "usage": usage, "finish": finish,
                "ttft_s": ttft, "first_chunk_s": first_chunk, "total_s": time.perf_counter() - t0}


def run_one(ep, seed, target, depth, max_tokens, max_len):
    row = {"target_tokens": target, "depth": depth}
    if max_len is not None and target + max_tokens > max_len:
        return {**row, "status": "skip",
                "note": f"target {target} + max_tokens {max_tokens} > max_model_len {max_len}"}
    h = Haystack(seed, target, depth)
    row.update(name=h.name, code=h.code)
    try:
        n, counted = fit(target, lambda n: ep.count(h.build(n)[0]))
        if counted is not None and counted > target:
            return {**row, "status": "skip", "note": f"the prompt frame alone is {counted} tokens"}
        messages, depth_actual = h.build(n)
        r = ep.chat(messages, max_tokens)
    except Exception as e:  # report, keep probing the other rows
        body = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else ""
        return {**row, "status": "error", "error": f"{type(e).__name__}: {e} {body}".strip()}
    ok = grade(r["answer"], h.code)
    prompt_tokens = r["usage"]["prompt_tokens"]
    return {**row, "status": "pass" if ok else "fail", "pass": ok, "prompt_tokens": prompt_tokens,
            "tokenized_tokens": counted, "depth_actual": round(depth_actual, 4), "filler_sentences": n,
            "answer": r["answer"].strip()[:200], "reasoning": r["reasoning"].strip()[:200],
            "completion_tokens": r["usage"].get("completion_tokens"), "finish_reason": r["finish"],
            # a stream that generated no text at all has no TTFT; its first chunk stands in (flagged)
            "ttft_s": round(r["ttft_s"] if r["ttft_s"] is not None else r["first_chunk_s"], 3),
            "ttft_from_first_chunk": r["ttft_s"] is None, "first_chunk_s": round(r["first_chunk_s"], 3),
            "total_s": round(r["total_s"], 3),
            "prefill_tok_s": round(prompt_tokens / max(r["ttft_s"] or r["first_chunk_s"], 1e-9), 1)}


HEADER = f"{'target':>7} {'actual':>7} {'depth':>5}  {'result':<6} {'ttft_s':>7} {'total_s':>7} {'tok/s':>7}  answer"


def table_row(r):
    lead = f"{r['target_tokens']:>7} {r.get('prompt_tokens', '-'):>7} {r['depth']:>5.2f}  {r['status'].upper():<6}"
    if r["status"] == "skip":
        return f"{lead} {r['note']}"
    if r["status"] == "error":
        return f"{lead} {r['error'][:120]}"
    answer = json.dumps(r["answer"][:60])
    if not r["answer"] and r["reasoning"]:
        answer += f" (reasoning: {json.dumps(r['reasoning'][:40])})"
    return f"{lead} {r['ttft_s']:>7.2f} {r['total_s']:>7.2f} {r['prefill_tok_s']:>7.0f}  {answer}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base")
    ap.add_argument("--model", default="ergo")
    ap.add_argument("--lengths", default="8k,32k,128k", help="prompt tokens per request; k = 1000")
    ap.add_argument("--depths", default="0.1,0.5,0.9", help="needle position, 0 = start of the document")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=None, help="default: random (it is printed and recorded)")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds without data before a request fails")
    ap.add_argument("--out", default="")
    ap.add_argument("--require-pass", action="store_true", help="exit 1 unless every tested row passes")
    ap.add_argument("--no-warmup", action="store_true")
    a = ap.parse_args()
    try:
        lengths, depths = parse_lengths(a.lengths), parse_depths(a.depths)
    except ValueError as e:
        ap.error(str(e))
    seed = a.seed if a.seed is not None else random.SystemRandom().randrange(10**6)
    ep = Endpoint(a.base.rstrip("/"), a.model, a.timeout)
    try:
        max_len = ep.max_model_len()
    except Exception as e:
        print(f"cannot read {ep.base}/v1/models: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"# max_model_len {max_len} (from /v1/models), seed {seed}, lengths {lengths} x depths {depths}, "
          f"max_tokens {a.max_tokens}", flush=True)
    rows, errors = [], 0
    if not a.no_warmup:
        h = Haystack(seed, "warmup", 0.5)
        n = int(min(2500, (max_len or 5000) // 2) / SENTENCE_TOKENS)
        try:
            t0 = time.perf_counter()
            ep.chat(h.build(n)[0], 4)
            print(f"# warmup ({n} sentences) took {time.perf_counter() - t0:.1f} s", flush=True)
        except Exception as e:
            errors += 1
            print(f"# warmup FAILED: {type(e).__name__}: {e}", flush=True)
    out = open(a.out, "w") if a.out else None
    print(HEADER, flush=True)
    for target in lengths:
        for depth in depths:
            row = {**run_one(ep, seed, target, depth, a.max_tokens, max_len), "seed": seed, "max_model_len": max_len}
            rows.append(row)
            print(table_row(row), flush=True)
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()
    if out:
        out.close()
    count = {s: sum(r["status"] == s for r in rows) for s in ("pass", "fail", "error", "skip")}
    errors += count["error"]
    tested = count["pass"] + count["fail"]
    print(f"needle: {count['pass']}/{tested} pass, {count['fail']} fail, {errors} errors, {count['skip']} skipped"
          + ("" if tested else " (NOTE: no length fit; nothing was tested)"), flush=True)
    if errors:
        return 1
    if a.require_pass and (count["fail"] or not count["pass"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
