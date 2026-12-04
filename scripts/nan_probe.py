#!/usr/bin/env python3
"""NaN responses under load: the quality prompt set, greedy with logprobs, many requests at once (issue #20).

usage: nan_probe.py run http://HOST:PORT --out nan.jsonl [--passes c16x2,c1x1,c24x2,c8x2] [--max-tokens 96]
                        [--prompts scripts/data/quality_prompts.jsonl] [--model ergo] [--top-logprobs 5]
                        [--deadline-s SECONDS] [--timeout 600] [--label NAME]
       nan_probe.py reports serve.log [--requests nan.jsonl]

run: a pass `c<C>x<R>` sends the prompt set R times with C requests in flight (c1: one at a time). Each request is
quality_probe.py's: a greedy chat completion with logprobs and top_logprobs, thinking off, its own cache_salt. When
a logprob is NaN, vLLM cannot serialize the response and answers HTTP 400 "Out of range float values are not JSON
compliant: nan" (job 9159870): that is a NaN failure, counted per prompt, repetition and pass, and so is a NaN or
inf logprob inside a 200 response (quality_probe's NonFiniteError). Every request is a JSONL row with its wall-clock
start and end. --deadline-s: no request starts later than that many seconds after the
first; the ones left are counted as skipped.

reports: the ERGO_NAN lines that a server with ERGO_NAN_CHECK=1 logged (plugin/vllm_ergo_xpu/nan_check.py): how many
workers had the checks on, each report's worker, layer and site with its verdict (where the NaN first appears) and
replay line, and the sites that failed again; repeats and tallies are counted per kind. With --requests (run's
JSONL), each NaN response is matched with the non-finite reports, repeats and tallied failures (a tally's first and
last) logged while it ran: by time, so with requests in flight together a match does not say whose failure it was. A
NaN response with none was not seen by the checks, so it came after the logits (the sampler, the logprobs) or from a
place they do not cover; once a worker caps its repeat lines, an unmatched response after that is inconclusive, and
so is one that ran while a report or a remap validation failed (listed with the reports; a failed validation counts as
a remap fault), and so is every one if no worker logged 'checks on'.

Exit status. run: 1 if a request failed for another reason (an HTTP error, a timeout, a response without logprobs):
the server broke. NaN failures are findings, as DRIFT verdicts are for quality_probe.py. reports: 1 if the log is
missing. Stdlib only.
"""
import argparse, datetime, json, re, sys, threading, time, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quality_probe as qp  # noqa: E402

PASS = re.compile(r"c(\d+)x(\d+)")
OUT_OF_RANGE = re.compile(r"Out of range float values are not JSON compliant: ?(-?\w+)", re.I)


def parse_passes(spec):
    """'c16x2,c1x1' (commas or spaces) -> [('c16x2', 16, 2), ('c1x1', 1, 1)]."""
    passes = []
    for item in re.split(r"[,\s]+", spec.strip()):
        m = PASS.fullmatch(item)
        if not m or int(m[1]) < 1 or int(m[2]) < 1:
            raise ValueError(f"bad pass {item!r}: want c<concurrency>x<repetitions>, both >= 1")
        passes.append((item, int(m[1]), int(m[2])))
    return passes


def classify(e):
    """(outcome, http status, detail) of a failed request: 'nan' for vLLM's out-of-range-float 400 (NaN or inf in
    the response) or a non-finite logprob that did arrive, 'error' otherwise."""
    if isinstance(e, qp.NonFiniteError):
        return "nan", 200, f"in a 200 response: {e}"
    if isinstance(e, urllib.error.HTTPError):
        body = e.read().decode(errors="replace")[:300]
        m = OUT_OF_RANGE.search(body)
        if e.code == 400 and m:
            return "nan", e.code, m[1]
        return "error", e.code, f"HTTP {e.code}: {body}"
    return "error", None, f"{type(e).__name__}: {e}"


def request(base, prompt, label, rep, a):
    row = {"pass": label, "rep": rep, "id": prompt["id"], "start": round(time.time(), 3)}
    try:
        tokens, _, _, _, finish = qp.parse_choice(qp.chat(base, a.model, prompt, a))
        row.update(outcome="ok", tokens=len(tokens), finish_reason=finish)
    except Exception as e:   # every failure is a row; the summary sorts them out
        row["outcome"], row["status"], row["detail"] = classify(e)
    row["end"] = round(time.time(), 3)
    return row


def run_pass(base, prompts, label, conc, reps, a, deadline, write):
    """One pass; rows of the requests sent, and how many were skipped at the deadline."""
    def task(job):
        rep, prompt = job
        if deadline is not None and time.time() > deadline:
            return None
        row = request(base, prompt, label, rep, a)
        write(row)
        if row["outcome"] != "ok":
            what = f"NaN failure ({row['detail']})" if row["outcome"] == "nan" else f"ERROR {row['detail'][:200]}"
            print(f"[{label} rep {rep}] {prompt['id']:<18} {what}", flush=True)
        return row

    with ThreadPoolExecutor(conc) as pool:
        done = list(pool.map(task, [(rep, p) for rep in range(1, reps + 1) for p in prompts]))
    rows = [r for r in done if r is not None]
    return rows, len(done) - len(rows)


def summarize(results):
    """Summary lines and a dict, from [(label, conc, reps, rows, skipped, seconds)]."""
    lines, by_prompt, total = [], {}, {"sent": 0, "ok": 0, "nan": 0, "error": 0, "skipped": 0, "tokens": 0}
    for label, conc, reps, rows, skipped, secs in results:
        n = {k: sum(r["outcome"] == k for r in rows) for k in ("ok", "nan", "error")}
        tokens = sum(r.get("tokens", 0) for r in rows)
        lines.append(f"pass {label} ({conc} at once, {reps} reps): {len(rows)} sent, {n['ok']} ok, {n['nan']} nan, "
                     f"{n['error']} errors, {skipped} skipped; {tokens} tokens in {secs:.0f} s")
        for r in rows:
            if r["outcome"] == "nan":
                by_prompt.setdefault(r["id"], []).append(f"{label} rep {r['rep']}")
        for k in n:
            total[k] += n[k]
        total["sent"] += len(rows)
        total["skipped"] += skipped
        total["tokens"] += tokens
    if by_prompt:
        lines.append("nan failures by prompt: " + "; ".join(f"{p} ({', '.join(w)})" for p, w in by_prompt.items()))
    return lines, {**total, "nan_by_prompt": by_prompt}


# ---- reports: ERGO_NAN lines in a server log --------------------------------------------------------------------
LINE = re.compile(r"^(?:\((?P<who>[^)]*?)(?: pid=(?P<pid>\d+))?\) )?(?P<level>[A-Z]+) (?P<ts>\d\d-\d\d \d\d:\d\d:\d\d)"
                  r"(?:\.\d+)? .*?ERGO_NAN (?:#(?P<n>\d+) )?(?P<msg>.*)$")
WHERE = re.compile(r"layer=(?P<layer>\S+) site=(?P<site>\S+) pp=(?P<pp>\d+) tp=(?P<tp>\d+)")
TALLY = re.compile(r"tally (?P<kind>[\w-]+): (?P<n>\d+) more events in forward passes \d+\.\.\d+ at "
                   r"(?P<t0>\d+(?:\.\d+)?)\.\.(?P<t1>\d+(?:\.\d+)?)")
CAPPED = ("repeats are tallied)", "repeats are logged)")   # the cap's marker; the second as logged before PR #25
KINDS = (("first non-finite value", "non-finite"), ("nondeterministic kernel output", "nondeterministic"),
         ("remap bookkeeping invalid", "remap"), ("remapped rows differ", "remap"),
         ("remap validation failed", "remap"), ("invalid topk_ids", "routes"))


def parse_log(path, year):
    """(workers with the checks on, reports in log order, repeats, tallies, capped, failed). A report: dict(kind, who,
    n, ts, layer, site, pp, tp, lines); the who/n pair groups a report's lines (report ids count per worker process). A
    tally: dict(kind, who, n, t0, t1). capped: (worker, kind) -> when its repeat lines stopped. failed: dict(ts, who,
    line) of each 'report failed', a failure the checks saw whose report was lost."""
    on, reports, repeats, tallies, capped, failed, by_key = 0, [], [], [], {}, [], {}
    for raw in Path(path).read_text(errors="replace").splitlines():
        m = LINE.match(raw)
        if not m:
            continue
        msg, ts = m["msg"], datetime.datetime.strptime(f"{year}-{m['ts']}", "%Y-%m-%d %H:%M:%S").timestamp()
        if msg.startswith("checks on"):
            on += 1
            continue
        key = (m["who"] or "", m["pid"] or "", m["n"])
        t = TALLY.match(msg)
        if t:
            tallies.append({"kind": t["kind"], "who": key[0], "n": int(t["n"]), "t0": float(t["t0"]),
                            "t1": float(t["t1"])})
            capped[key[0], t["kind"]] = min(capped.get((key[0], t["kind"]), ts), float(t["t0"]))
            continue
        if msg.startswith("repeat "):
            w = WHERE.search(msg)
            kind = msg[len("repeat "):].split(":", 1)[0]
            repeats.append({"ts": ts, **(w.groupdict() if w else {}), "who": key[0], "line": msg, "kind": kind})
            if msg.endswith(CAPPED):
                capped[key[0], kind] = min(capped.get((key[0], kind), ts), ts)
            continue
        if msg.startswith("report failed"):   # before the id lookup: its id may be an earlier report's
            failed.append({"ts": ts, "who": key[0], "line": msg})
            continue
        if key in by_key:
            by_key[key]["lines"].append(msg)
            continue
        kind = next((k for prefix, k in KINDS if msg.startswith(prefix)), None)
        if kind is None:
            continue
        w = WHERE.search(msg)
        by_key[key] = r = {"kind": kind, "who": key[0], "n": key[2], "ts": ts, "lines": [msg],
                           **(w.groupdict() if w else {"layer": "?", "site": "?", "pp": "?", "tp": "?"})}
        reports.append(r)
    return on, reports, repeats, tallies, capped, failed


def cmd_reports(a):
    if not Path(a.log).is_file():
        print(f"no server log at {a.log}")
        return 1
    rows = qp.load_jsonl(a.requests) if a.requests and Path(a.requests).is_file() else []
    meta = next((r["meta"] for r in rows if "meta" in r), {})
    year = int(meta.get("started", time.strftime("%Y"))[:4])
    on, reports, repeats, tallies, capped, failed = parse_log(a.log, year)
    count = {k: sum(r["kind"] == k for r in reports) for _, k in KINDS}
    more = {k: f"+{sum(r['kind'] == k for r in repeats)} repeats, +{sum(t['n'] for t in tallies if t['kind'] == k)} "
               "tallied" for k in ("non-finite", "nondeterministic")}
    print(f"ERGO_NAN in {Path(a.log).name}: checks on in {on} workers; {count['non-finite']} first non-finite reports "
          f"({more['non-finite']}), {count['nondeterministic']} nondeterministic kernels ({more['nondeterministic']}), "
          f"{count['remap']} remap faults, {count['routes']} invalid routes")
    nondet = [r for r in reports if r["kind"] == "nondeterministic"]
    for r in [r for r in reports if r["kind"] != "nondeterministic"] + nondet[:5]:
        verdict = [line for line in r["lines"] if line.startswith(("NaN first appears", "came from upstream",
                                                                     "replay of", "a third run", "KV cache"))]
        head = r["lines"][0] if r["kind"] != "non-finite" else f"layer={r['layer']} site={r['site']}"
        print(f"  {r['kind']} #{r['n']} {r['who'] or '?'} pp={r['pp']} tp={r['tp']} at "
              f"{time.strftime('%H:%M:%S', time.localtime(r['ts']))}: {head}" + "".join(f" | {v}" for v in verdict))
    for f in failed:
        print(f"  {f['who'] or '?'} at {time.strftime('%H:%M:%S', time.localtime(f['ts']))}: {f['line']}")
    if nondet:   # a kernel that is nondeterministic by design shows up at every layer: one line per site
        by_site = {}
        for r in nondet:
            by_site.setdefault(r["site"], []).append(r)
        print("nondeterministic kernels by site: " + ", ".join(
            f"{site} ({len({r['layer'] for r in rs})} layers, {len({r['who'] for r in rs})} workers)"
            for site, rs in sorted(by_site.items(), key=lambda kv: -len(kv[1]))))
    sites = {}
    for r in [r for r in reports if r["kind"] == "non-finite"] + [r for r in repeats if r["kind"] == "non-finite"]:
        k = f"layer={r.get('layer')} site={r.get('site')}"
        sites[k] = sites.get(k, 0) + 1
    if sites:
        print("non-finite sites (reports + repeats): " + ", ".join(f"{k} x{n}" for k, n in
                                                                  sorted(sites.items(), key=lambda kv: -kv[1])))
    nan_rows = [r for r in rows if r.get("outcome") == "nan"]
    if nan_rows:   # 2 s of slack: the log's timestamps are whole seconds
        # a tally names the times of its first and last failure only: a response inside its range without either
        # end matches none (and is past its worker's repeat cap, so inconclusive)
        times = [r["ts"] for r in reports + repeats if r["kind"] == "non-finite"]
        times += [t[end] for t in tallies if t["kind"] == "non-finite" for end in ("t0", "t1")]
        seen = [r for r in nan_rows if any(r["start"] - 2 <= t <= r["end"] + 2 for t in times)]
        caps = [ts for (_, kind), ts in capped.items() if kind == "non-finite"]
        gaps = [(f["ts"], "a report failed while they ran, so its failure is unlogged") for f in failed]
        gaps += [(r["ts"], "remap validation failed while they ran, so a layer's permuted rows went unchecked")
                 for r in reports if r["lines"][0].startswith("remap validation failed")]

        def doubt(r):   # why an unmatched NaN response is inconclusive; None if it is not
            if not on:
                return "no worker logged 'checks on', so none is known to have checked"
            if caps and r["end"] + 2 >= min(caps):
                return (f"non-finite repeats capped on {len(caps)} workers from "
                        f"{time.strftime('%H:%M:%S', time.localtime(min(caps)))}, so a report may be unlogged")
            return next((why for t, why in gaps if r["start"] - 2 <= t <= r["end"] + 2), None)

        why = {}
        for r in [r for r in nan_rows if r not in seen and doubt(r)]:
            why.setdefault(doubt(r), []).append(r)
        unseen = [r for r in nan_rows if r not in seen and not doubt(r)]
        fmt = "{id} ({pass} rep {rep})".format
        line = f"NaN responses with an ERGO_NAN non-finite report while they ran: {len(seen)} of {len(nan_rows)}"
        for reason, doubtful in why.items():
            line += f"; inconclusive ({reason}): " + ", ".join(fmt(**r) for r in doubtful)
        if unseen:
            line += (f"; without one: {', '.join(fmt(**r) for r in unseen)} -> not seen by the checks: after the "
                     "logits (sampler, logprobs) or unchecked")
        print(line)
    return 0


def cmd_run(a):
    try:
        passes = parse_passes(a.passes)
    except ValueError as e:
        print(f"nan_probe.py: {e}", file=sys.stderr)
        return 2
    prompts = qp.load_jsonl(a.prompts)
    base = a.base.rstrip("/")
    t0 = time.time()
    deadline = t0 + a.deadline_s if a.deadline_s is not None else None
    lock = threading.Lock()
    results = []
    with open(a.out, "w") as out:
        def write(row):
            with lock:
                out.write(json.dumps(row) + "\n")
                out.flush()

        write({"meta": {"label": a.label, "base": base, "passes": a.passes, "max_tokens": a.max_tokens,
                        "top_logprobs": a.top_logprobs, "prompts": a.prompts, "n_prompts": len(prompts),
                        "deadline_s": a.deadline_s, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}})
        for label, conc, reps in passes:
            t = time.time()
            rows, skipped = run_pass(base, prompts, label, conc, reps, a, deadline, write)
            results.append((label, conc, reps, rows, skipped, time.time() - t))
            print(summarize(results[-1:])[0][0], flush=True)
        lines, total = summarize(results)
        write({"summary": total})
    names = len(total["nan_by_prompt"])
    lines.append(f"nan probe{' ' + a.label if a.label else ''}: {total['sent']} requests, {total['nan']} nan "
                 f"in {names} prompts, {total['error']} errors, {total['skipped']} skipped; {total['tokens']} tokens "
                 f"in {time.time() - t0:.0f} s")
    print("\n".join(lines[len(results):]), flush=True)
    return 1 if total["error"] else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="send the prompt set in passes and count the NaN responses")
    r.add_argument("base")
    r.add_argument("--out", required=True)
    r.add_argument("--passes", default="c16x2,c1x1,c24x2,c8x2",
                   help="c<concurrency>x<repetitions>, separated by commas or spaces")
    r.add_argument("--prompts", default=str(qp.PROMPTS))
    r.add_argument("--model", default="ergo")
    r.add_argument("--max-tokens", type=int, default=96)
    r.add_argument("--top-logprobs", type=int, default=5)
    r.add_argument("--thinking", action="store_true", help="leave Ergo's reasoning on (default: off)")
    r.add_argument("--deadline-s", type=float, default=None, help="start no request after this many seconds")
    r.add_argument("--timeout", type=float, default=600, help="per request, seconds")
    r.add_argument("--label", default="")
    p = sub.add_parser("reports", help="summarize a server log's ERGO_NAN reports")
    p.add_argument("log")
    p.add_argument("--requests", default="", help="run's JSONL: match NaN responses with reports by time")
    a = ap.parse_args(argv)
    return cmd_run(a) if a.cmd == "run" else cmd_reports(a)


if __name__ == "__main__":
    sys.exit(main())
