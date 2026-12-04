#!/usr/bin/env python3
"""Raw Ergo outputs for agent-shaped requests, control tokens kept (issue #20).

usage: toolcall_probe.py run http://HOST:PORT --out raw.jsonl [--requests scripts/data/toolcall_requests.jsonl]
                             [--only ID,...] [--n 100] [--parallel 32] [--max-tokens 2048] [--temperature 1.0]
                             [--top-p 0.99] [--time-budget SECONDS] [--ctrl-logprobs] [--seed S] [--model ergo]

`run` (stdlib only) renders each request (messages + tools, as an agent sent them) to token ids with the
server's /tokenize, which uses the same renderer as chat completions. It then samples N completions of those
ids from /v1/completions with skip_special_tokens false and return_token_ids, so each output keeps its CONTROL
tokens (<ctrl1>..<ctrl4>, <ctrl100>). Sampling defaults to the model card's temperature 1.0 and top_p 0.99,
which is what the harnesses get: none of them sends its own (scripts/data/toolcall_requests.jsonl). Requests
run --parallel at a time, interleaved, so a run cut short by --time-budget stays balanced. Everything goes to
--out as JSONL, one line as soon as it is known: a meta line, one prompt line per request, one output (or
error) line per sample, a done line. --ctrl-logprobs also stores, at the positions where a control token was
sampled or had p >= 0.1%, the log-probabilities of the control tokens (`logprob_token_ids`; off by default:
logprobs have not run on the XPU server yet). Exits 1 if a request failed or nothing was sampled.
"""
import argparse
import collections
import concurrent.futures
import json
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
    a = ap.parse_args(argv)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
