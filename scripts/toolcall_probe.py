#!/usr/bin/env python3
"""Raw Ergo outputs for agent-shaped requests, and what the `ergo` parser makes of them (issue #20).

usage: toolcall_probe.py run http://HOST:PORT --out raw.jsonl [--requests scripts/data/toolcall_requests.jsonl]
                             [--only ID,...] [--n 100] [--parallel 32] [--max-tokens 2048] [--temperature 1.0]
                             [--top-p 0.99] [--time-budget SECONDS] [--ctrl-logprobs] [--seed S] [--model ergo]
       toolcall_probe.py classify raw.jsonl [--json report.json] [--examples 3] [--chunks 1,2,3,5,8]

`run` (stdlib only) renders each request (messages + tools, as an agent sent them) to token ids with the
server's /tokenize, which uses the same renderer as chat completions. It then samples N completions of those
ids from /v1/completions with skip_special_tokens false and return_token_ids, so each output keeps its CONTROL
tokens (<ctrl1>..<ctrl4>, <ctrl100>). Sampling defaults to the model card's temperature 1.0 and top_p 0.99,
which is what the harnesses get: none of them sends its own (scripts/data/toolcall_requests.jsonl). Every
sample is capped at --max-tokens (default 2048), on purpose, to bound the run: the agents themselves allow up
to 32000 (OpenClaude, Claude Code) or set no limit (Codex). A sample the cap stops is classed `truncated`,
never as one of the malformed classes, so the cap cannot inflate those rates; check that class's count before
reading the others (job 9160006: 0 of 2,137 truncated). Raise --max-tokens if it is not small. Requests
run --parallel at a time, interleaved, so a run cut short by --time-budget stays balanced. Everything goes to
--out as JSONL, one line as soon as it is known: a meta line, one prompt line per request, one output (or
error) line per sample, a done line. --ctrl-logprobs also stores, at the positions where a control token was
sampled or had p >= 0.1%, the log-probabilities of the control tokens (`logprob_token_ids`; off by default:
logprobs have not run on the XPU server yet). Exits 1 if a request failed or nothing was sampled.

`classify` (needs vLLM 0.26 and the plugin: the frameworks python with PYTHONPATH=plugin, and the
checkpoint's tokenizer.model from $MODEL) reads the token ids alone to put each output in one class:
  ctrl3_in_reasoning  a call opened by <ctrl3> before <ctrl2> closed reasoning (job 9159761, toy-027)
  truncated           stopped by max_tokens
  no_ctrl2            the turn ended inside reasoning: any answer is in reasoning (toy-009, toy-024)
  call_no_ctrl3       a call body in content without <ctrl3> (a stray <ctrl4>, or bare call JSON)
  call_no_ctrl4       a call still open when the turn ended
  bad_json            a call body that is not {"name": str, "arguments": object}
  multiple_calls      two or more well-formed calls
  call                one well-formed call
  content             an answer in content, no call
  other               anything else (stray control tokens, a second <ctrl2>, ...)
Then it replays each output through the parser exactly as vLLM 0.26 serves it: the DelegatingParser that
`--reasoning-parser ergo --tool-call-parser ergo` builds (two ErgoParser adapters), fed by vLLM's own
incremental detokenizer one token per delta (`stream`), also in coalesced deltas of --chunks tokens (a busy
server merges deltas), non-streaming (`full`), and the final parse /v1/responses makes with the streamed
parser (`responses_final`); and through ErgoParser alone (`engine_stream`, `engine_full`). Each result is
checked against the raw output: call_lost (a call the model wrote, with or without <ctrl3>, did not come out
as a call), call_in_content / call_in_reasoning (and its text went there), no_answer (no content and no call:
what Codex reports as "no last agent message"), content_lost, ctrl_text (control-token text in a field), and
call_garbled (a call came out that the output does not hold, e.g. from a body that is not JSON).
It prints counts per class and per request, the outcomes per class and path, and examples; --json writes
every output's analysis and results.
"""
import argparse
import collections
import concurrent.futures
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_REQUESTS = Path(__file__).resolve().parent / "data" / "toolcall_requests.jsonl"
# Ergo's CONTROL pieces (tokenizer.model; README "Prompt format"). classify checks them against the tokenizer.
CTRL = {"<eos>": 1, "<ctrl0>": 7, "<ctrl1>": 8, "<ctrl2>": 9, "<ctrl3>": 10, "<ctrl4>": 11, "<ctrl100>": 248}
LOGPROB_IDS = [CTRL[k] for k in ("<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>", "<eos>")]
LOGPROB_FLOOR = -6.9  # ln(0.001): keep a position's control-token logprobs from p >= 0.1% on


# ---------------------------------------------------------------- run (stdlib) ----

def post(base, path, body, timeout):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:300]
        raise RuntimeError(f"HTTP {e.code} on {path}: {detail}") from None


def get(base, path, timeout=30):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return json.loads(r.read())


def load_requests(path, only):
    reqs = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if only:
        want = set(only.split(","))
        missing = want - {r["id"] for r in reqs}
        if missing:
            raise SystemExit(f"--only: no request {sorted(missing)} in {path}")
        reqs = [r for r in reqs if r["id"] in want]
    return reqs


def tokenize(base, model, req):
    body = req["body"]
    payload = {"model": model, "messages": body["messages"], "add_generation_prompt": True}
    if body.get("tools"):
        payload["tools"] = body["tools"]
    if body.get("chat_template_kwargs"):
        payload["chat_template_kwargs"] = body["chat_template_kwargs"]
    return post(base, "/tokenize", payload, timeout=120)["tokens"]


def compact_logprobs(logprobs):
    """[[position, sampled id, its logprob, {control id: logprob}]] where a control token was sampled or
    had p >= 0.1% (`return_tokens_as_token_ids` keys: "token_id:N")."""
    if not logprobs:
        return None

    def tid(key):
        return int(key.split(":", 1)[1]) if key.startswith("token_id:") else CTRL.get(key)

    out = []
    for i, (token, lp, top) in enumerate(zip(logprobs.get("tokens") or [], logprobs.get("token_logprobs") or [],
                                             logprobs.get("top_logprobs") or [])):
        sampled = tid(token) if isinstance(token, str) else None
        ctrl = {t: round(v, 3) for k, v in (top or {}).items()
                if (t := tid(k)) in LOGPROB_IDS and v is not None and v > -1e9}
        if sampled in LOGPROB_IDS or any(v >= LOGPROB_FLOOR for v in ctrl.values()):
            out.append([i, sampled, None if lp is None else round(lp, 4), ctrl])
    return out


def complete(base, model, prompt_ids, a, rep_seed, ctrl_logprobs):
    body = {"model": model, "prompt": prompt_ids, "max_tokens": a.max_tokens, "temperature": a.temperature,
            "top_p": a.top_p, "skip_special_tokens": False, "return_token_ids": True}
    if rep_seed is not None:
        body["seed"] = rep_seed
    if ctrl_logprobs:
        body.update(logprobs=len(LOGPROB_IDS), logprob_token_ids=LOGPROB_IDS, return_tokens_as_token_ids=True)
    t0 = time.time()
    r = post(base, "/v1/completions", body, timeout=a.timeout)
    choice = r["choices"][0]
    if choice.get("token_ids") is None:
        raise RuntimeError("the server returned no token_ids (return_token_ids unsupported?)")
    out = {"finish_reason": choice.get("finish_reason"), "stop_reason": choice.get("stop_reason"),
           "token_ids": choice["token_ids"], "text": choice.get("text"), "usage": r.get("usage"),
           "elapsed_s": round(time.time() - t0, 2)}
    if ctrl_logprobs:
        out["ctrl_logprobs"] = compact_logprobs(choice.get("logprobs"))
    return out


def run(a):
    base = a.base.rstrip("/")
    reqs = load_requests(a.requests, a.only)
    t_start = time.time()
    deadline = time.monotonic() + a.time_budget if a.time_budget else None
    cards = get(base, "/v1/models").get("data") or [{}]
    card = next((c for c in cards if c.get("id") == a.model), cards[0])
    max_len = card.get("max_model_len")
    out = open(a.out, "w")

    def emit(rec):
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()

    emit({"type": "meta", "tool": "toolcall_probe", "base": base, "model": a.model, "max_model_len": max_len,
          "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)), "requests_file": str(a.requests),
          "n": a.n, "parallel": a.parallel, "max_tokens": a.max_tokens, "temperature": a.temperature,
          "top_p": a.top_p, "seed": a.seed, "time_budget": a.time_budget, "ctrl_ids": CTRL,
          "ctrl_logprobs": a.ctrl_logprobs})
    prompts = {}
    for req in reqs:
        ids = tokenize(base, a.model, req)
        prompts[req["id"]] = ids
        note = None
        if req.get("prompt_tokens") is not None and req["prompt_tokens"] != len(ids):
            note = f"rendered to {len(ids)} tokens, the request set says {req['prompt_tokens']}"
            print(f"WARNING {req['id']}: {note}", flush=True)
        if max_len and len(ids) + a.max_tokens > max_len:
            raise SystemExit(f"{req['id']}: {len(ids)} prompt + {a.max_tokens} new tokens > max_model_len {max_len}")
        emit({"type": "prompt", "request": req["id"], "harness": req.get("harness"), "api": req.get("api"),
              "turn": req.get("turn"), "expect": req.get("expect"), "prompt_tokens": len(ids), "note": note,
              "body": {k: v for k, v in req["body"].items() if k != "messages"}, "prompt_token_ids": ids})
        print(f"{req['id']}: {len(ids)} prompt tokens", flush=True)

    tasks = [(rep, i, req) for rep in range(a.n) for i, req in enumerate(reqs)]   # interleaved

    def work(task):
        rep, i, req = task
        if deadline is not None and time.monotonic() > deadline:
            return task, None, "skipped"
        seed = None if a.seed is None else a.seed + 1000 * rep + i
        try:
            return task, complete(base, a.model, prompts[req["id"]], a, seed, a.ctrl_logprobs), None
        except Exception as e:  # recorded, the run goes on
            return task, None, f"{type(e).__name__}: {e}"

    stats = collections.defaultdict(collections.Counter)
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.parallel) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(work, t) for t in tasks]):
            (rep, _, req), res, err = fut.result()
            s = stats[req["id"]]
            if err == "skipped":
                s["skipped"] += 1
                continue
            if err:
                s["errors"] += 1
                emit({"type": "error", "request": req["id"], "rep": rep, "error": err})
                print(f"ERROR {req['id']} #{rep}: {err}", flush=True)
                continue
            s["outputs"] += 1
            s[f"finish:{res['finish_reason']}"] += 1
            s["tokens"] += len(res["token_ids"])
            emit({"type": "output", "request": req["id"], "rep": rep, **res})
    wall = round(time.time() - t_start, 1)
    total = collections.Counter()
    for req in reqs:
        s = stats[req["id"]]
        total.update(s)
        mean = s["tokens"] / s["outputs"] if s["outputs"] else 0
        print(f"{req['id']}: {s['outputs']} outputs, {s['errors']} errors, {s['skipped']} skipped (time budget), "
              f"finish {', '.join(f'{k[7:]}={v}' for k, v in sorted(s.items()) if k.startswith('finish:'))}, "
              f"mean {mean:.0f} new tokens", flush=True)
    emit({"type": "done", "outputs": total["outputs"], "errors": total["errors"], "skipped": total["skipped"],
          "new_tokens": total["tokens"], "wall_s": wall})
    out.close()
    print(f"done: {total['outputs']} outputs, {total['errors']} errors, {total['skipped']} skipped, "
          f"{total['tokens']} new tokens in {wall} s -> {a.out}", flush=True)
    return 1 if total["errors"] or not total["outputs"] else 0


# ---------------------------------------------------------------- the shape of a raw output (pure python) ----

CLASSES = ("ctrl3_in_reasoning", "truncated", "no_ctrl2", "call_no_ctrl3", "call_no_ctrl4", "bad_json",
           "multiple_calls", "call", "content", "other")
SHORT = {"<ctrl0>": "<0>", "<ctrl1>": "<1>", "<ctrl2>": "<2>", "<ctrl3>": "<3>", "<ctrl4>": "<4>",
         "<ctrl100>": "<100>", "<eos>": "<eos>"}
BARE_CALL = re.compile(r'\{\s*"name"\s*:\s*"')
CTRL_TEXT = re.compile(r"<ctrl\d+>|<eos>|<bos>|<pad>|<unk>")


def call_of(text):
    """(name, arguments) of an Ergo call body `{"name": ..., "arguments": {...}}`, or (None, why not)."""
    try:
        obj = json.loads(text)
    except ValueError as e:
        return None, f"not JSON: {e}"
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None, "JSON without a string `name`"
    args = obj.get("arguments", {})
    if not isinstance(args, dict):
        return None, "`arguments` is not an object"
    return obj["name"], args


def initial_state(prompt_ids, ctrl):
    """Where the output starts, from the prompt tail: the last <ctrl1>/<ctrl2> of the open turn decides."""
    for t in reversed(prompt_ids):
        if t == ctrl["<ctrl1>"]:
            return "reasoning"
        if t == ctrl["<ctrl2>"]:
            return "content"
        if t == ctrl["<ctrl0>"]:
            break
    return "reasoning"


def analyze(prompt_ids, out_ids, finish_reason, ctrl, decode, special=()):
    """The structure of one output from its token ids alone (no vLLM): its class, flags, a skeleton (control
    tokens as <N>, text runs as ~), the reasoning and content text outside calls, and its calls (each with the
    state it was opened in and any control tokens inside its body)."""
    names = {v: k for k, v in ctrl.items()}
    special = set(special) - set(names)
    state = start = initial_state(prompt_ids, ctrl)
    spans = {"reasoning": [], "content": []}
    calls, cur, flags, skeleton = [], None, collections.Counter(), []
    seen_ctrl2 = False

    def mark(s):
        if not (s == "~" and skeleton and skeleton[-1] == "~"):
            skeleton.append(s)

    ended = False
    for i, t in enumerate(out_ids):
        name = names.get(t)
        if name is None and t in special:
            flags["stray_special"] += 1
            mark(f"<sp{t}>")
            continue
        if name is None:
            mark("~")
            if ended:
                flags["text_after_end"] += 1
            (cur["ids"] if cur is not None else spans[state]).append(t)
            continue
        mark(SHORT[name])
        if cur is not None and name in ("<ctrl0>", "<ctrl1>", "<ctrl2>"):
            cur["inside"].append(name)
        if name in ("<ctrl100>", "<eos>"):
            if i != len(out_ids) - 1:
                flags["end_token_mid_output"] += 1
            ended = True
        elif name == "<ctrl1>":
            if state == "content" and cur is None:
                state = "reasoning"
                flags["reopened_reasoning"] += 1
            else:
                flags["stray_ctrl1"] += 1
        elif name == "<ctrl2>":
            if state == "reasoning":
                state, seen_ctrl2 = "content", True
            else:
                flags["extra_ctrl2"] += 1
        elif name == "<ctrl3>":
            if cur is not None:
                flags["nested_ctrl3"] += 1
                cur["closed"] = False
                calls.append(cur)
            cur = {"opened_in": state, "ids": [], "inside": [], "closed": False}
        elif name == "<ctrl4>":
            if cur is not None:
                cur["closed"] = True
                calls.append(cur)
                cur = None
            else:
                flags[f"stray_ctrl4_in_{state}"] += 1
        else:  # <ctrl0>
            flags["stray_ctrl0"] += 1
    if cur is not None:
        calls.append(cur)
    reasoning, content = decode(spans["reasoning"]), decode(spans["content"])
    for c in calls:
        c["body"] = decode(c.pop("ids"))
        c["name"], detail = call_of(c["body"].strip())
        c["valid"] = c["name"] is not None
        c["arguments"] = detail if c["valid"] else None
        c["error"] = None if c["valid"] else detail
    bare = bare_calls(content)
    if BARE_CALL.search(reasoning):
        flags["call_json_in_reasoning"] += 1
    in_reasoning = [c for c in calls if c["opened_in"] == "reasoning"]
    in_content = [c for c in calls if c["opened_in"] == "content"]
    if in_reasoning:
        cls = "ctrl3_in_reasoning"
        flags["ctrl2_inside_call" if any("<ctrl2>" in c["inside"] for c in in_reasoning)
              else "ctrl2_after_call" if seen_ctrl2 else "ctrl2_never"] += 1
    elif finish_reason == "length":
        cls = "truncated"
        flags[f"truncated_in_{'call' if cur is not None else state}"] += 1
    elif start == "reasoning" and not seen_ctrl2:
        cls = "no_ctrl2"
    elif (flags["stray_ctrl4_in_content"] or bare) and not in_content:
        cls = "call_no_ctrl3"
    elif any(not c["closed"] for c in in_content):
        cls = "call_no_ctrl4"
    elif any(not c["valid"] for c in in_content):
        cls = "bad_json"
    elif any(flags[f] for f in ("stray_ctrl0", "stray_ctrl1", "stray_ctrl4_in_reasoning", "stray_ctrl4_in_content",
                                "stray_special", "extra_ctrl2", "nested_ctrl3", "text_after_end",
                                "end_token_mid_output")):
        cls = "other"
    elif len(in_content) > 1:
        cls = "multiple_calls"
    elif in_content:
        cls = "call"
    elif content.strip():
        cls = "content"
    else:
        cls = "other"
        flags["empty_content"] += 1
    # The calls the model meant: every body that parses, wherever it was opened, and bare call JSON in content.
    intended = [c for c in calls if c["valid"]] + bare
    return {"class": cls, "flags": dict(flags), "skeleton": "".join(skeleton), "start": start,
            "reasoning": reasoning, "content": content, "calls": calls, "bare_calls": bare,
            "intended": [(c["name"], c["arguments"], c["body"]) for c in intended]}


def bare_calls(text):
    """Ergo call objects written as plain text (no <ctrl3>): [{"name", "arguments", "body"}]."""
    found, decoder = [], json.JSONDecoder()
    for m in BARE_CALL.finditer(text):
        try:
            obj, end = decoder.raw_decode(text, m.start())
        except ValueError:
            continue
        name, args = call_of(json.dumps(obj))
        if name is not None:
            found.append({"name": name, "arguments": args, "body": text[m.start():end]})
    return found


def judge(an, res):
    """Labels for one parser result against the raw output's analysis (empty: nothing lost). A lost call whose
    text turned up in content or reasoning adds call_in_content / call_in_reasoning."""
    labels = []
    got = [(c["name"], _args(c["arguments"])) for c in res["calls"]]
    lost = []
    for name, args, body in an["intended"]:
        if (name, args) in got:
            got.remove((name, args))
        else:
            labels.append("call_lost")
            lost.append(body)
    if got:
        labels.append("call_garbled")
    content, reasoning = res["content"] or "", res["reasoning"] or ""
    frags = [frag for body in lost for frag in _fragments(body)]
    if any(f in content for f in frags):
        labels.append("call_in_content")
    if any(f in reasoning for f in frags):
        labels.append("call_in_reasoning")
    if not content.strip() and not res["calls"]:
        labels.append("no_answer")
    raw_content = CTRL_TEXT.sub("", an["content"]).strip()   # control-token text is judged as ctrl_text below
    if raw_content and raw_content not in CTRL_TEXT.sub("", content):
        labels.append("content_lost")
    raw_text = an["reasoning"] + an["content"] + "".join(c["body"] for c in an["calls"])
    fields = [content, reasoning] + [c["arguments"] or "" for c in res["calls"]]
    if any(m.group(0) not in raw_text for f in fields for m in CTRL_TEXT.finditer(f)):
        labels.append("ctrl_text")
    return sorted(set(labels), key=labels.index)


def _args(arguments):
    try:
        return json.loads(arguments) if arguments else {}
    except ValueError:
        return arguments


def _fragments(body):
    """Pieces of a call body that should never show up in content or reasoning: the arguments' JSON text
    as the model wrote it (from `"arguments":` on) and the head of the body."""
    body = body.strip()
    out = []
    at = body.find('"arguments"')
    if at >= 0:
        tail = body[at + len('"arguments"'):].lstrip(" :")
        if len(tail) >= 8:
            out.append(tail[:24])
    if len(body) >= 12:
        out.append(body[:24])
    return out


# ---------------------------------------------------------------- classify (vLLM) ----

class _SharedVocab:
    """The tokenizer, with one vocab for all parsers: ErgoTokenizer.get_vocab() copies its 262K entries, once per
    parser engine, which made most of a replay's time (the parsers only read it)."""

    def __init__(self, tok):
        self._tok, self._vocab = tok, tok.get_vocab()

    def get_vocab(self):
        return self._vocab

    def __len__(self):
        return len(self._tok)

    def __getattr__(self, name):
        return getattr(self._tok, name)


class Replayer:
    """Feeds raw outputs to the `ergo` parsers the way vLLM 0.26's server does."""

    def __init__(self, model_dir, tokenizer=None):
        import vllm_ergo_xpu
        from vllm_ergo_xpu.tokenizer import ErgoTokenizer

        vllm_ergo_xpu.register()
        from vllm.parser.parser_manager import ParserManager
        from vllm.sampling_params import SamplingParams

        self.tok = tokenizer or ErgoTokenizer.from_pretrained(model_dir)
        self._ptok = _SharedVocab(self.tok)   # what the parsers and the detokenizer get
        self.server_cls = ParserManager.get_parser(tool_parser_name="ergo", reasoning_parser_name="ergo",
                                                   enable_auto_tools=True)
        self.sampling = SamplingParams(skip_special_tokens=False, max_tokens=1)
        self.stop_ids = {self.tok.control_ids["<ctrl100>"], self.tok.eos_token_id}

    def request(self, body):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

        payload = {"model": "ergo", "messages": [{"role": "user", "content": "-"}], "stream": True}
        if body.get("tools"):
            payload["tools"] = body["tools"]
        if body.get("tool_choice"):
            payload["tool_choice"] = body["tool_choice"]
        return ChatCompletionRequest.model_validate(payload)

    def deltas(self, prompt_ids, out_ids, finish_reason, chunk):
        """(delta_text, delta_token_ids, finished) as the server's SlowIncrementalDetokenizer makes them;
        the text of a stop token is left out, as without include_stop_str_in_output."""
        import types

        from vllm.v1.engine.detokenizer import SlowIncrementalDetokenizer

        req = types.SimpleNamespace(sampling_params=self.sampling, prompt_token_ids=list(prompt_ids),
                                    prompt_embeds=None)
        detok = SlowIncrementalDetokenizer(self._ptok, req)
        stopped = finish_reason == "stop" and bool(out_ids) and out_ids[-1] in self.stop_ids
        for i in range(0, len(out_ids), chunk):
            new = list(out_ids[i:i + chunk])
            last = i + chunk >= len(out_ids)
            detok.update(new, stopped and last)
            yield detok.get_next_output_text(last, delta=True), new, last

    def stream(self, parser, request, prompt_ids, out_ids, finish_reason, chunk):
        reasoning, content, calls = [], [], {}
        for text, ids, last in self.deltas(prompt_ids, out_ids, finish_reason, chunk):
            dm = parser.parse_delta(delta_text=text, delta_token_ids=ids, request=request,
                                    prompt_token_ids=list(prompt_ids), finished=last)
            if dm is None:
                continue
            reasoning.append(dm.reasoning or "")
            content.append(dm.content or "")
            for tc in dm.tool_calls or []:
                entry = calls.setdefault(tc.index, {"name": "", "arguments": ""})
                if tc.function is not None:
                    entry["name"] += tc.function.name or ""
                    entry["arguments"] += tc.function.arguments or ""
        return {"reasoning": "".join(reasoning), "content": "".join(content),
                "calls": [calls[k] for k in sorted(calls)]}

    def full(self, parser, request, prompt_ids, out_ids, finish_reason):
        text = "".join(t for t, _, _ in self.deltas(prompt_ids, out_ids, finish_reason, max(1, len(out_ids))))
        reasoning, content, calls = parser.parse(text, request, enable_auto_tools=True,
                                                 model_output_token_ids=list(out_ids))
        return {"reasoning": reasoning or "", "content": content or "",
                "calls": [{"name": c.name, "arguments": c.arguments} for c in calls or []]}

    def replay(self, body, prompt_ids, out_ids, finish_reason, chunks):
        from vllm_ergo_xpu.parser import ErgoParser

        kwargs = body.get("chat_template_kwargs") or {}

        def server():
            request = self.request(body)
            parser = self.server_cls(self._ptok, request.tools, chat_template_kwargs=kwargs, model_config=None)
            parser.adjust_request(request)
            return parser, request

        res = {}
        parser, request = server()
        res["stream"] = self.stream(parser, request, prompt_ids, out_ids, finish_reason, 1)
        res["responses_final"] = self.full(parser, request, prompt_ids, out_ids, finish_reason)
        for k in chunks:
            if k != 1:
                res[f"stream/{k}"] = self.stream(*server(), prompt_ids, out_ids, finish_reason, k)
        res["full"] = self.full(*server(), prompt_ids, out_ids, finish_reason)
        request = self.request(body)
        res["engine_stream"] = self.stream(ErgoParser(self._ptok, request.tools, chat_template_kwargs=kwargs),
                                           request, prompt_ids, out_ids, finish_reason, 1)
        res["engine_full"] = self.full(ErgoParser(self._ptok, request.tools, chat_template_kwargs=kwargs), request,
                                       prompt_ids, out_ids, finish_reason)
        return res


def read_raw(path):
    meta, prompts, outputs, errors = None, {}, [], []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        kind = rec.get("type")
        if kind == "meta":
            meta = rec
        elif kind == "prompt":
            prompts[rec["request"]] = rec
        elif kind == "output":
            outputs.append(rec)
        elif kind == "error":
            errors.append(rec)
    return meta or {}, prompts, outputs, errors


def show(text, limit=240):
    text = text.replace("\n", "\\n")
    return text if len(text) <= limit else text[:limit // 2] + " ... " + text[-limit // 2:]


def classify_outputs(replayer, prompts, outputs, chunks):
    """Analysis, replay and judgement of every output, in order."""
    tok = replayer.tok
    special = tok.all_special_ids
    rows = []
    for rec in outputs:
        prompt = prompts.get(rec["request"])
        if prompt is None:
            print(f"WARNING output of {rec['request']} #{rec.get('rep')} has no prompt line; skipped")
            continue
        ids, pids = rec["token_ids"], prompt["prompt_token_ids"]
        an = analyze(pids, ids, rec.get("finish_reason"), tok.control_ids | {"<eos>": tok.eos_token_id},
                     tok.decode, special)
        res = replayer.replay(prompt["body"], pids, ids, rec.get("finish_reason"), chunks)
        verdicts = {path: judge(an, r) for path, r in res.items()}
        rows.append({"request": rec["request"], "rep": rec.get("rep"), "class": an["class"], "flags": an["flags"],
                     "skeleton": an["skeleton"], "new_tokens": len(ids), "finish_reason": rec.get("finish_reason"),
                     "analysis": an, "results": res, "verdicts": verdicts,
                     "ctrl_logprobs": rec.get("ctrl_logprobs"), "text": tok.decode(ids)})
    return rows


SEEN = ("call", "answer", "nothing", "call_as_text")


def seen(row):
    """What an agent got from the stream: a call, an answer, nothing, or call text as its answer."""
    res, verdict = row["results"]["stream"], row["verdicts"]["stream"]
    if res["calls"]:
        return "call"
    if "call_in_content" in verdict:
        return "call_as_text"
    return "answer" if res["content"].strip() else "nothing"


def report(rows, prompts, errors, examples, out=None):
    p = lambda *s: print(*s, file=out or sys.stdout)  # noqa: E731
    n = len(rows)
    by_class = collections.Counter(r["class"] for r in rows)
    p(f"\n## {n} outputs of {len(prompts)} requests" + (f" ({len(errors)} failed requests)" if errors else ""))
    p(f"{'class':<20}{'n':>6}{'%':>8}   top skeletons")
    for cls in CLASSES:
        if by_class[cls]:
            sk = collections.Counter(r["skeleton"] for r in rows if r["class"] == cls).most_common(3)
            p(f"{cls:<20}{by_class[cls]:>6}{100 * by_class[cls] / n:>7.1f}%   "
              + "  ".join(f"{s} x{c}" for s, c in sk))
    p("\n## classes per request")
    for rid in prompts:
        rs = [r for r in rows if r["request"] == rid]
        if rs:
            c = collections.Counter(r["class"] for r in rs)
            p(f"{rid:<20}{len(rs):>5}  " + ", ".join(f"{k} {c[k]}" for k in CLASSES if c[k]))
    p("\n## what the agent got from the stream, per request: a call, an answer, nothing (Codex: \"no last agent "
      "message\"), or a lost call's text as the answer (OpenClaude, toy-027)")
    for rid, prompt in prompts.items():
        rs = [r for r in rows if r["request"] == rid]
        if rs:
            c = collections.Counter(seen(r) for r in rs)
            p(f"{rid:<20}{len(rs):>5}  expect {prompt.get('expect') or '?':<7}" +
              "".join(f"{k} {c[k]} ({100 * c[k] / len(rs):.1f}%)  " for k in SEEN if c[k]))
    paths = list(rows[0]["verdicts"]) if rows else []
    p("\n## what the parser lost, per class (stream: chat/responses SSE; full: non-streaming)")
    labels = ("call_lost", "call_in_content", "call_in_reasoning", "no_answer", "content_lost", "ctrl_text",
              "call_garbled")
    p(f"{'class':<20}{'path':<8}{'ok':>5}" + "".join(f"{lab:>{len(lab) + 2}}" for lab in labels))
    for cls in CLASSES:
        rs = [r for r in rows if r["class"] == cls]
        if not rs:
            continue
        for path in ("stream", "full"):
            vs = [r["verdicts"][path] for r in rs]
            p(f"{cls:<20}{path:<8}{sum(not v for v in vs):>5}" +
              "".join(f"{sum(lab in v for v in vs):>{len(lab) + 2}}" for lab in labels))
    p("\n## paths that disagree with `stream` (same output, other delivery; tool-call ids ignored)")
    for path in paths:
        if path == "stream":
            continue
        diff = [r for r in rows if r["results"][path] != r["results"]["stream"]]
        if diff:
            c = collections.Counter(r["class"] for r in diff)
            p(f"{path:<16}{len(diff):>5}  " + ", ".join(f"{k} {c[k]}" for k in CLASSES if c[k]))
    p("\n## examples")
    for cls in CLASSES:
        rs = [r for r in rows if r["class"] == cls]
        bad = [r for r in rs if r["verdicts"]["stream"]] or rs
        for r in bad[:examples]:
            p(f"[{cls}] {r['request']} #{r['rep']}  {r['skeleton']}  flags {r['flags']}  "
              f"finish {r['finish_reason']}, {r['new_tokens']} tokens")
            p(f"    raw: {show(r['text'])}")
            for path in ("stream", "full"):
                res = r["results"][path]
                calls = "; ".join(f"{c['name']}({show(c['arguments'] or '', 80)})" for c in res["calls"]) or "-"
                p(f"    {path:<6} {r['verdicts'][path] or 'ok'}: reasoning={show(res['reasoning'], 90)!r} "
                  f"content={show(res['content'], 90)!r} calls={calls}")
            if r["ctrl_logprobs"]:
                p(f"    control-token logprobs [pos, sampled, lp, {{id: lp}}]: {r['ctrl_logprobs'][:6]}")


def classify(a):
    import os

    meta, prompts, outputs, errors = read_raw(a.raw)
    if not outputs:
        print(f"no outputs in {a.raw}")
        return 1
    model_dir = a.model_dir or os.environ.get("MODEL", "/lus/flare/projects/ModCon/ogokdemir/models/Ergo")
    replayer = Replayer(model_dir)
    ctrl = replayer.tok.control_ids | {"<eos>": replayer.tok.eos_token_id}
    for name, tid in (meta.get("ctrl_ids") or CTRL).items():
        if ctrl.get(name) != tid:
            raise SystemExit(f"the tokenizer's {name} is {ctrl.get(name)}, the capture used {tid}")
    chunks = [int(k) for k in a.chunks.split(",")]
    t0 = time.time()
    rows = classify_outputs(replayer, prompts, outputs, chunks)
    print(f"classified {len(rows)} outputs of {a.raw} in {time.time() - t0:.0f} s"
          f" (sampling: temperature {meta.get('temperature')}, top_p {meta.get('top_p')}, "
          f"max_tokens {meta.get('max_tokens')})")
    report(rows, prompts, errors, a.examples)
    if a.json:   # results of the other paths only where they differ from `stream` (its verdicts are all kept)
        for r in rows:
            r["results"] = {k: v for k, v in r["results"].items() if k in ("stream", "full") or v != r["results"]["stream"]}
        Path(a.json).write_text(json.dumps({"meta": meta, "errors": errors, "outputs": rows}, ensure_ascii=False))
        print(f"\nwrote {a.json}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="sample raw outputs from an endpoint")
    r.add_argument("base")
    r.add_argument("--out", required=True)
    r.add_argument("--requests", default=str(DEFAULT_REQUESTS))
    r.add_argument("--only", default="", help="comma-separated request ids")
    r.add_argument("--model", default="ergo")
    r.add_argument("--n", type=int, default=100, help="samples per request")
    r.add_argument("--parallel", type=int, default=32)
    r.add_argument("--max-tokens", type=int, default=2048)
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--top-p", type=float, default=0.99)
    r.add_argument("--seed", type=int, default=None, help="per-sample seeds seed + 1000*rep + request index")
    r.add_argument("--time-budget", type=float, default=0, help="seconds; samples not started by then are skipped")
    r.add_argument("--timeout", type=float, default=900, help="seconds per request")
    r.add_argument("--ctrl-logprobs", action="store_true", help="store control-token logprobs (see above)")
    c = sub.add_parser("classify", help="classify a run's raw outputs and replay them through the parser")
    c.add_argument("raw")
    c.add_argument("--json", default="")
    c.add_argument("--examples", type=int, default=3)
    c.add_argument("--chunks", default="1,2,3,5,8", help="delta sizes to replay the stream with")
    c.add_argument("--model-dir", default="", help="checkpoint dir with tokenizer.model (default: $MODEL)")
    a = ap.parse_args(argv)
    return run(a) if a.cmd == "run" else classify(a)


if __name__ == "__main__":
    sys.exit(main())
