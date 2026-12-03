#!/usr/bin/env python3
"""Measure how many long contexts an endpoint holds before vLLM preempts (issues #7, #15, #17).

usage: kv_probe.py http://HOST:PORT [--model ergo] [--len 60000] [--levels 1,4,8,16]
                   [--max-tokens 32] [--out kv.jsonl]

For each level k, sends k concurrent /v1/completions requests, each with a distinct
~LEN-token prompt (no shared prefix, like independent agents). It polls /metrics every
0.5 s and reports the peak `vllm:kv_cache_usage_perc`, the preemptions during the level,
the actual prompt tokens (from usage) and the wall time. Peak usage divided by the total
resident tokens gives the effective KV cost per token, which shows whether the
sliding-window layers' out-of-window blocks are freed. Stdlib only.
"""
import argparse, json, re, threading, time, urllib.request

WORDS = ("time year people way day man thing woman life child world school state family "
         "student group country problem hand part place case week company system program "
         "question work government number night point home water room mother area money").split()


def metrics(base):
    txt = urllib.request.urlopen(base + "/metrics", timeout=10).read().decode()
    def get(name):
        m = re.search(rf"^{name}(?:{{[^}}]*}})? ([0-9.eE+-]+)$", txt, re.M)
        return float(m.group(1)) if m else float("nan")
    return {"kv": get("vllm:kv_cache_usage_perc"), "preempt": get("vllm:num_preemptions_total"),
            "running": get("vllm:num_requests_running"), "waiting": get("vllm:num_requests_waiting")}


def prompt(n_words, seed):
    # distinct per request from the first token on: no prefix-cache sharing
    return f"Document {seed}: " + " ".join(WORDS[(seed * 31 + i * 7) % len(WORDS)] for i in range(n_words))


def complete(base, model, text, max_tokens, out, i):
    body = json.dumps({"model": model, "prompt": text, "max_tokens": max_tokens,
                       "temperature": 0, "ignore_eos": True}).encode()
    req = urllib.request.Request(base + "/v1/completions", data=body,
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    try:
        r = json.loads(urllib.request.urlopen(req, timeout=3600).read())
        out[i] = (time.time() - t0, r["usage"]["prompt_tokens"], None)
    except Exception as e:  # report, don't abort the level
        out[i] = (time.time() - t0, 0, f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--model", default="ergo")
    ap.add_argument("--len", type=int, default=60000, help="approx prompt tokens per request")
    ap.add_argument("--levels", default="1,4,8,16")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    base = a.base.rstrip("/")
    rows = []
    for k in [int(x) for x in a.levels.split(",")]:
        before = metrics(base)
        res = [None] * k
        th = [threading.Thread(target=complete, args=(base, a.model, prompt(a.len, 1000 * k + i),
                                                      a.max_tokens, res, i)) for i in range(k)]
        t0 = time.time()
        [t.start() for t in th]
        peak = 0.0
        while any(t.is_alive() for t in th):
            m = metrics(base)
            peak = max(peak, m["kv"])
            time.sleep(0.5)
        after = metrics(base)
        toks = [r[1] for r in res]
        row = {"concurrency": k, "prompt_tokens_mean": round(sum(toks) / k),
               "resident_tokens": sum(toks), "peak_kv_usage": round(peak, 4),
               "preemptions": after["preempt"] - before["preempt"],
               "errors": [r[2] for r in res if r[2]], "wall_s": round(time.time() - t0, 1)}
        if peak > 0:
            row["pool_tokens_equiv_at_100pct"] = round(sum(toks) / peak)
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")


if __name__ == "__main__":
    main()
