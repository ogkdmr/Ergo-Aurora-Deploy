#!/usr/bin/env python3
"""Measure how many long contexts an endpoint holds before vLLM preempts (issues #7, #15, #17).

usage: kv_probe.py http://HOST:PORT [--model ergo] [--len 60000] [--levels 1,4,8,16]
                   [--max-tokens 32] [--out kv.jsonl] [--require-resident]

For each level k, sends k concurrent /v1/completions requests, each with a distinct
~LEN-token prompt (no shared prefix, like independent agents). It polls /metrics every
0.5 s and reports the peak `vllm:kv_cache_usage_perc`, the peak number of running
requests, the preemptions during the level, the actual prompt tokens (from usage) and
the wall time.

Capacity is only measured when all k contexts are resident at once. Prefill is
serialized (chunked, max_num_batched_tokens), so early requests must still be decoding
when the last one finishes prefilling: give --max-tokens > (k-1) * prefill_time *
decode_rate. Rows where peak_running < k are flagged `all_resident: false`, and their
usage is not a capacity measurement (job 9158755 made this mistake with --max-tokens 32).
Otherwise, peak usage divided by the resident tokens gives the effective KV cost per
token. Stdlib only.

Exits 1, after printing and writing every row, if any request failed, or with
--require-resident (capacity runs) if any level did not hold all its contexts at once.
"""
import argparse, json, re, sys, threading, time, urllib.request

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
    ap.add_argument("--require-resident", action="store_true",
                    help="capacity run: fail unless every level holds all its contexts at once")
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
        peak_running = 0.0
        while any(t.is_alive() for t in th):
            m = metrics(base)
            peak = max(peak, m["kv"])
            peak_running = max(peak_running, m["running"])
            time.sleep(0.5)
        after = metrics(base)
        toks = [r[1] for r in res]
        row = {"concurrency": k, "prompt_tokens_mean": round(sum(toks) / k),
               "resident_tokens": sum(toks), "peak_kv_usage": round(peak, 4),
               "peak_running": peak_running, "all_resident": peak_running >= k,
               "preemptions": after["preempt"] - before["preempt"],
               "errors": [r[2] for r in res if r[2]], "wall_s": round(time.time() - t0, 1)}
        if peak > 0 and peak_running >= k:
            row["pool_tokens_equiv_at_100pct"] = round(sum(toks) / peak)
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
    failed = any(r["errors"] for r in rows) or (a.require_resident and not all(r["all_resident"] for r in rows))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
