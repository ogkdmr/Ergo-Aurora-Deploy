#!/usr/bin/env python3
"""Numerical agreement of two server configurations on a fixed prompt set (issues #6, #17).

usage: quality_probe.py run http://HOST:PORT --out run.jsonl [--prompts scripts/data/quality_prompts.jsonl]
                        [--model ergo] [--max-tokens 128] [--top-logprobs 5] [--thinking] [--label NAME]
                        [--timeout 900]
       quality_probe.py compare A.jsonl B.jsonl [--noise A2.jsonl] [--tie 0.5] [--max-mean-dlp 0.05]
                        [--noise-ratio 2] [--json out.json] [--require-pass]

run: sends every prompt of the set, one at a time, as a greedy (temperature 0) chat completion with
thinking off (--thinking turns it on), and writes the generated token ids with their logprobs and the
top-k alternatives (JSONL: a meta line, then one row per prompt). Each request has its own cache_salt:
a rerun on the same server prefills again instead of reading the first run's KV from the prefix cache.

Why /v1/chat/completions with logprobs, top_logprobs, return_token_ids and return_tokens_as_token_ids
(all in vLLM 0.26), not /v1/completions on the rendered prompt: Ergo's chat framing is CONTROL pieces,
which text never encodes to, so a text prompt would first need its ids from /tokenize (a second request
and a second code path). The chat route renders the prompt on the server, as for an agent's request;
it returns the prompt ids, so compare can check that both runs saw the same prompt; and its logprobs
cover every generated token (as ids, not strings that two tokens can share), before the reasoning and
tool parsers touch the text.

compare: per prompt and over all prompts, for the tokens that A and B generated:
  first divergence  the first position where the tokens differ (or where one output ends)
  agreement         tokens identical before the divergence, as a share of the longer output
  exact match       identical outputs
  |dlogprob|        |logprob_A - logprob_B| of the same token in the same context, on the shared prefix
  swing             at a flip, how far the two runs moved apart on the two tokens they chose: the gap by
                    which A preferred its token plus the gap by which B preferred its own (each from that
                    run's top-k; a lower bound if a token is outside it). It is the same kind of delta as
                    |dlogprob|, over two tokens; a flip that swings at most --tie nats is a near-tie
and a verdict line. CONSISTENT: mean |dlogprob| at most --max-mean-dlp, and no flip known to swing wider. With
--noise (A's configuration run again: the run-to-run noise floor), the limits widen to --noise-ratio
times the floor's mean |dlogprob| and its number of wide flips. DRIFT otherwise: a finding to look at, not a
failed run. Greedy outputs on this stack are not reproducible run to run (JOURNAL, 2026-12-03), so
exact matches alone prove little; the noise floor is the yardstick. The default limits are provisional
until node runs calibrate them.

Exit status. run: 1 if any request failed; it stops at the first response without logprobs. compare: 1
if no prompt is comparable, or with --require-pass if the verdict is not CONSISTENT. Stdlib only.
"""
import argparse, hashlib, json, math, os, statistics, sys, time, urllib.error, urllib.request
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent / "data" / "quality_prompts.jsonl"


class ProtocolError(Exception):
    """The server answered, but without the logprobs or token ids this probe needs."""


class NonFiniteError(Exception):
    """A logprob is NaN or infinite: the server's numbers are broken for this prompt (Python's json accepts NaN)."""


def finite_row(row):
    """True if every chosen and top-k logprob of a run row is a finite number."""
    return all(math.isfinite(x) for x in row["logprobs"]) and all(
        math.isfinite(lp) for entry in row["top"] for _, lp in entry)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else json.dumps(data).encode()).hexdigest()


def token_id(entry):
    """A logprob entry's token with return_tokens_as_token_ids: 'token_id:123' -> 123."""
    t = entry.get("token") or ""
    if not t.startswith("token_id:"):
        raise ProtocolError(f"logprob token {t!r} is not a token id (return_tokens_as_token_ids ignored?)")
    return int(t[len("token_id:"):])


def parse_choice(r):
    """(tokens, logprobs, top, text, finish_reason) of a chat completion with logprobs."""
    ch = r["choices"][0]
    content = (ch.get("logprobs") or {}).get("content")
    if not content:
        raise ProtocolError("the response has no logprobs")
    ids = [token_id(e) for e in content]
    tokens = ch.get("token_ids")
    if tokens is not None and list(tokens) != ids:
        raise ProtocolError("token_ids and the logprob tokens disagree")
    top = [[[token_id(t), t["logprob"]] for t in e.get("top_logprobs") or []] for e in content]
    msg = ch.get("message") or {}
    calls = [f"{(c.get('function') or {}).get('name')}({(c.get('function') or {}).get('arguments')})"
             for c in msg.get("tool_calls") or []]
    text = " ".join([msg.get("content") or ""] + calls).strip()
    logprobs = [e["logprob"] for e in content]
    if not finite_row({"logprobs": logprobs, "top": top}):
        bad = next(i for i, e in enumerate(zip(logprobs, top))
                   if not math.isfinite(e[0]) or not all(math.isfinite(lp) for _, lp in e[1]))
        raise NonFiniteError(f"non-finite logprob at generated token {bad}")
    return ids, logprobs, top, text, ch.get("finish_reason")


def chat(base, model, prompt, a):
    body = {"model": model, "messages": prompt["messages"], "max_tokens": a.max_tokens, "temperature": 0,
            "logprobs": True, "top_logprobs": a.top_logprobs, "return_token_ids": True,
            "return_tokens_as_token_ids": True, "cache_salt": os.urandom(16).hex(),
            "chat_template_kwargs": {"enable_thinking": a.thinking}}
    if prompt.get("tools"):
        body["tools"] = prompt["tools"]
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=a.timeout).read())


def max_model_len(base, model):
    data = json.loads(urllib.request.urlopen(base + "/v1/models", timeout=60).read()).get("data") or []
    return next((m for m in data if m.get("id") == model), data[0] if data else {}).get("max_model_len")


def cmd_run(a):
    prompts = load_jsonl(a.prompts)
    base = a.base.rstrip("/")
    meta = {"label": a.label, "base": base, "model": a.model, "max_tokens": a.max_tokens,
            "top_logprobs": a.top_logprobs, "thinking": a.thinking, "prompts": str(a.prompts),
            "prompts_sha256": sha256(Path(a.prompts).read_bytes()), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        meta["max_model_len"] = max_model_len(base, a.model)
    except Exception as e:  # informational; the requests themselves will tell whether the server works
        meta["max_model_len"] = None
        print(f"# /v1/models: {type(e).__name__}: {e}", flush=True)
    errors, ok, gen_tokens, gen_s = 0, 0, 0, 0.0
    t_run = time.perf_counter()
    with open(a.out, "w") as out:
        out.write(json.dumps({"meta": meta}) + "\n")
        for i, p in enumerate(prompts, 1):
            row, stop = {"id": p["id"], "category": p.get("category")}, False
            t0 = time.perf_counter()
            try:
                r = chat(base, a.model, p, a)
                tokens, logprobs, top, text, finish = parse_choice(r)
                prompt_ids = r.get("prompt_token_ids")
                if not prompt_ids:   # without them two runs cannot be shown to have seen the same prompt
                    raise ProtocolError("the response has no prompt_token_ids (return_token_ids ignored?)")
                row.update(prompt_tokens=(r.get("usage") or {}).get("prompt_tokens"),
                           prompt_sha256=sha256(prompt_ids), tokens=tokens,
                           logprobs=logprobs, top=top, finish_reason=finish, text=text[:300],
                           elapsed_s=round(time.perf_counter() - t0, 3))
            except Exception as e:  # report, keep going (unless the server cannot give logprobs at all)
                body = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else ""
                row["error"] = f"{type(e).__name__}: {e} {body}".strip()
                stop = isinstance(e, ProtocolError)
            out.write(json.dumps(row) + "\n")
            out.flush()
            if "error" in row:
                errors += 1
                print(f"[{i:2}/{len(prompts)}] {p['id']:<18} ERROR {row['error'][:200]}", flush=True)
                if stop:
                    print("stopping: this server does not return what the comparison needs", flush=True)
                    break
                continue
            ok += 1
            gen_tokens += len(row["tokens"])
            gen_s += row["elapsed_s"]
            mean_lp = statistics.fmean(row["logprobs"]) if row["logprobs"] else float("nan")
            print(f"[{i:2}/{len(prompts)}] {p['id']:<18} {row['prompt_tokens']} prompt tokens -> {len(row['tokens'])} "
                  f"({finish}) in {row['elapsed_s']:.1f} s, mean logprob {mean_lp:.3f}", flush=True)
    print(f"quality run{' ' + a.label if a.label else ''}: {ok}/{len(prompts)} prompts ok, {errors} errors; {gen_tokens} tokens "
          f"generated in {time.perf_counter() - t_run:.0f} s ({gen_tokens / max(gen_s, 1e-9):.1f} tok/s per request)",
          flush=True)
    return 1 if errors else 0


def margin(run, i, other):
    """(gap, exact): how many nats `other` was behind the token this run chose at position i. When `other` is
    not in the run's top-k, the gap to the last top-k entry is a lower bound (exact False)."""
    top = run["top"][i]
    lp = next((lp for tid, lp in top if tid == other), None)
    if lp is not None:
        return run["logprobs"][i] - lp, True
    return run["logprobs"][i] - min((lp for _, lp in top), default=run["logprobs"][i]), False


def compare_pair(a, b, tie):
    """Agreement of two outputs of one prompt: a result dict and the |dlogprob| list of the shared prefix."""
    ta, tb = a["tokens"], b["tokens"]
    n = min(len(ta), len(tb))
    div = next((i for i in range(n) if ta[i] != tb[i]), None)
    if div is None and len(ta) != len(tb):
        div = n   # one output is a prefix of the other
    shared = len(ta) if div is None else div
    dlp = [abs(a["logprobs"][i] - b["logprobs"][i]) for i in range(shared)]
    res = {"id": a["id"], "category": a.get("category"), "n_a": len(ta), "n_b": len(tb), "first_divergence": div,
           "shared": shared, "agreement": shared / max(len(ta), len(tb), 1), "exact": div is None,
           "mean_dlp": statistics.fmean(dlp) if dlp else None, "max_dlp": max(dlp) if dlp else None,
           "max_dlp_at": max(range(shared), key=dlp.__getitem__) if dlp else None,
           "flip": div is not None and div < n, "swing": None, "swing_exact": None, "near_tie": None}
    if res["flip"]:   # both runs chose a token here, from the same context
        (ma, ea), (mb, eb) = margin(a, div, tb[div]), margin(b, div, ta[div])
        swing = max(ma, 0.0) + max(mb, 0.0)   # greedy: each run's own choice leads, so both gaps are >= 0
        res.update(swing=swing, swing_exact=ea and eb)
        # near-tie only when known to be; wide when even the lower bound is; else unknown (None)
        res["near_tie"] = (swing <= tie) if ea and eb else (False if swing > tie else None)
    return res, dlp


def compare_runs(rows_a, rows_b, tie):
    """Per-prompt results, the summary, and what was left out, for two runs' rows (meta lines dropped)."""
    by_b = {r["id"]: r for r in rows_b if "id" in r}
    results, dlps = [], []
    excluded = {"missing": [], "errors": [], "non_finite": [], "prompt_unverified": [], "prompt_mismatch": []}
    for ra in (r for r in rows_a if "id" in r):
        rb = by_b.get(ra["id"])
        if rb is None:
            excluded["missing"].append(ra["id"])
        elif "error" in ra or "error" in rb:
            excluded["errors"].append(ra["id"])
        elif not (finite_row(ra) and finite_row(rb)):   # e.g. NaN written by an older run
            excluded["non_finite"].append(ra["id"])
        elif not (ra.get("prompt_sha256") and rb.get("prompt_sha256")):   # fail closed: no evidence of one prompt
            excluded["prompt_unverified"].append(ra["id"])
        elif ra["prompt_sha256"] != rb["prompt_sha256"]:
            excluded["prompt_mismatch"].append(ra["id"])
        else:
            res, dlp = compare_pair(ra, rb, tie)
            results.append(res)
            dlps += [(x, ra["id"], i) for i, x in enumerate(dlp)]
    ids_a = {r["id"] for r in rows_a if "id" in r}
    excluded["missing"] += [i for i in by_b if i not in ids_a]
    return results, summarize(results, dlps), excluded


def summarize(results, dlps):
    diverged = [r for r in results if not r["exact"]]
    divs = sorted(r["first_divergence"] for r in diverged)
    flips = [r for r in diverged if r["flip"]]
    values = sorted(x for x, _, _ in dlps)
    worst = max(dlps) if dlps else None
    return {"prompts": len(results), "exact": len(results) - len(diverged),
            "first_divergence_median": statistics.median(divs) if divs else None,
            "first_divergence_min": divs[0] if divs else None,
            "agreement_mean": statistics.fmean(r["agreement"] for r in results) if results else None,
            "shared_tokens": len(values), "mean_dlp": statistics.fmean(values) if values else None,
            "p99_dlp": values[min(len(values) - 1, int(0.99 * len(values)))] if values else None,
            "max_dlp": worst[0] if worst else None, "max_dlp_where": [worst[1], worst[2]] if worst else None,
            "flips": len(flips), "near_tie_flips": sum(r["near_tie"] is True for r in flips),
            "hard_flips": sum(r["near_tie"] is False for r in flips),
            "unknown_flips": sum(r["near_tie"] is None for r in flips), "ended_early": len(diverged) - len(flips)}


def verdict(s, floor, a):
    """(word, reason): CONSISTENT or DRIFT (NO DATA when nothing was comparable)."""
    if not s["prompts"]:
        return "NO DATA", "no prompt was comparable"
    limit, allowed, why = a.max_mean_dlp, 0, f"<= {a.max_mean_dlp:.4f}"
    if floor and floor["prompts"]:
        limit = max(a.max_mean_dlp, a.noise_ratio * (floor["mean_dlp"] or 0.0))
        allowed = a.noise_ratio * floor["hard_flips"]
        why = (f"<= {limit:.4f}: {a.noise_ratio:g}x the noise floor {floor['mean_dlp'] or 0.0:.4f}, "
               f"or the {a.max_mean_dlp:g} minimum")
    mean, problems = s["mean_dlp"] or 0.0, []
    if mean > limit:
        problems.append(f"mean |dlogprob| {mean:.4f} > {limit:.4f}")
    if s["hard_flips"] > allowed:
        problems.append(f"{s['hard_flips']} of {s['flips']} flips swing wider than {a.tie:g} nats (allowed {allowed:g})")
    if problems:
        return "DRIFT", "; ".join(problems)
    return "CONSISTENT", (f"mean |dlogprob| {mean:.4f} {why}; {s['near_tie_flips']}/{s['flips']} flips near-ties "
                          f"(swing <= {a.tie:g}); exact {s['exact']}/{s['prompts']}")


def fmt(x, spec):
    """format(x, spec), or a dash as wide as the spec's width for None."""
    if x is not None:
        return format(x, spec)
    width = spec.split(".")[0].rstrip("dfg")
    return format("-", f">{width}") if width else "-"


def describe(s, excluded):
    ex = {k: len(v) for k, v in excluded.items()}
    where = s["max_dlp_where"]
    return [f"compared {s['prompts']} prompts; excluded {sum(ex.values())} (missing {ex['missing']}, errors "
            f"{ex['errors']}, non-finite {ex['non_finite']}, prompt unverified {ex['prompt_unverified']}, "
            f"prompt mismatch {ex['prompt_mismatch']})",
            f"exact match {s['exact']}/{s['prompts']}; first divergence median {fmt(s['first_divergence_median'], 'g')}, "
            f"min {fmt(s['first_divergence_min'], 'd')}; agreement before divergence {fmt(s['agreement_mean'], '.3f')} "
            "(mean share of the longer output)",
            f"|dlogprob| over {s['shared_tokens']} shared tokens: mean {fmt(s['mean_dlp'], '.4f')}, p99 "
            f"{fmt(s['p99_dlp'], '.4f')}, max {fmt(s['max_dlp'], '.4f')}"
            + (f" ({where[0]} @ {where[1]})" if where else ""),
            f"divergences {s['flips'] + s['ended_early']}: {s['near_tie_flips']} near-tie flips, {s['hard_flips']} "
            f"wide, {s['unknown_flips']} undecided (tokens outside the top-k), {s['ended_early']} where one output ended"]


def cmd_compare(a):
    rows_a, rows_b = load_jsonl(a.a), load_jsonl(a.b)
    meta_a = next((r["meta"] for r in rows_a if "meta" in r), {})
    meta_b = next((r["meta"] for r in rows_b if "meta" in r), {})
    print(f"A: {meta_a.get('label') or '?'} ({a.a})\nB: {meta_b.get('label') or '?'} ({a.b})")
    for k in ("max_tokens", "top_logprobs", "thinking", "prompts_sha256", "model"):
        if k in meta_a and k in meta_b and meta_a[k] != meta_b[k]:
            print(f"WARNING: A and B differ in {k}: {meta_a[k]} vs {meta_b[k]}")
    results, s, excluded = compare_runs(rows_a, rows_b, a.tie)
    print(f"{'id':<18} {'category':<9} {'nA':>4} {'nB':>4} {'div':>4} {'agree':>6} {'mean|dlp|':>10} "
          f"{'max|dlp|':>9} {'swing':>7}")
    for r in results:
        kind = {None: " ?" if r["flip"] else "", True: " tie", False: " WIDE"}[r["near_tie"]]
        swing = fmt(r["swing"], "6.3f") if r["swing"] is None or r["swing_exact"] else f">{r['swing']:.3f}"
        print(f"{r['id']:<18} {r['category'] or '':<9} {r['n_a']:>4} {r['n_b']:>4} "
              f"{'=' if r['exact'] else r['first_divergence']:>4} {r['agreement']:>6.3f} {fmt(r['mean_dlp'], '10.4f')} "
              f"{fmt(r['max_dlp'], '9.4f')} {swing:>7}{kind}")
    for k, ids in excluded.items():
        if ids:
            print(f"excluded ({k}): {', '.join(ids)}")
    lines = describe(s, excluded)
    floor = None
    if a.noise:
        rows_n = load_jsonl(a.noise)
        label = next((r["meta"] for r in rows_n if "meta" in r), {}).get("label") or Path(a.noise).name
        _, floor, _ = compare_runs(rows_a, rows_n, a.tie)
        lines.append(f"noise floor (A vs {label}): mean |dlogprob| {fmt(floor['mean_dlp'], '.4f')} over "
                     f"{floor['shared_tokens']} tokens, exact {floor['exact']}/{floor['prompts']}, wide flips "
                     f"{floor['hard_flips']}, first divergence median {fmt(floor['first_divergence_median'], 'g')}")
    word, reason = verdict(s, floor, a)
    lines.append(f"verdict: {word} ({reason})")
    print("\n".join(lines))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"a": a.a, "b": a.b, "summary": s, "noise_floor": floor, "verdict": word, "reason": reason,
                       "excluded": excluded, "prompts": results}, f, indent=1)
    if word == "NO DATA":
        return 1
    return 1 if a.require_pass and word != "CONSISTENT" else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="generate greedily on the prompt set and save tokens and logprobs")
    r.add_argument("base")
    r.add_argument("--out", required=True)
    r.add_argument("--prompts", default=str(PROMPTS))
    r.add_argument("--model", default="ergo")
    r.add_argument("--max-tokens", type=int, default=128)
    r.add_argument("--top-logprobs", type=int, default=5, help="alternatives kept per position (for the swing at a flip)")
    r.add_argument("--thinking", action="store_true", help="leave Ergo's reasoning on (default: off)")
    r.add_argument("--label", default="", help="a name for this run, shown by compare")
    r.add_argument("--timeout", type=float, default=900)
    c = sub.add_parser("compare", help="agreement and logprob deltas of two runs")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--noise", default="", help="A's configuration run again: the noise floor for the verdict")
    c.add_argument("--tie", type=float, default=0.5, help="largest swing (nats) of a near-tie flip")
    c.add_argument("--max-mean-dlp", type=float, default=0.05, help="mean |dlogprob| limit (nats) of CONSISTENT")
    c.add_argument("--noise-ratio", type=float, default=2.0, help="how far above the noise floor is still noise")
    c.add_argument("--json", default="", help="write the per-prompt results and the summary here")
    c.add_argument("--require-pass", action="store_true", help="exit 1 unless the verdict is CONSISTENT")
    a = ap.parse_args(argv)
    return cmd_run(a) if a.cmd == "run" else cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
