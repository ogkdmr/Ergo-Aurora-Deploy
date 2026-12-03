"""Summarize a vLLM torch-profiler trace (one rank) from scripts/bench.py --profile.

usage: python scripts/profile_summary.py <trace.json.gz> [--top 15]

Prints, for the profiled decode window:
  - host time per `ergo::*` scope (needs ERGO_PROFILE_SCOPES=1 at run time)
  - device kernel time grouped by kernel name
  - device busy time vs. the window's wall time (the gap is launch/sync/idle)
"""
import argparse, collections, gzip, json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    ev = json.load(gzip.open(a.trace) if a.trace.endswith(".gz") else open(a.trace))
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    X = [e for e in ev if e.get("ph") == "X" and "dur" in e]
    kern = [e for e in X if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    scopes = [e for e in X if e.get("cat") == "user_annotation" and e["name"].startswith("ergo::")]
    t0 = min(e["ts"] for e in X)
    t1 = max(e["ts"] + e["dur"] for e in X)
    wall = (t1 - t0) / 1e3

    agg = collections.defaultdict(lambda: [0.0, 0])
    for e in scopes:
        agg[e["name"]][0] += e["dur"] / 1e3
        agg[e["name"]][1] += 1
    tot = sum(v[0] for v in agg.values())
    print(f"window wall {wall:.1f} ms | scoped host time {tot:.1f} ms")
    print("\n| ergo scope (host) | ms | % of scoped | calls |\n|---|---|---|---|")
    for k, (ms, n) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
        print(f"| {k[6:]} | {ms:.1f} | {100 * ms / max(tot, 1e-9):.1f} | {n} |")

    kagg = collections.defaultdict(lambda: [0.0, 0])
    for e in kern:
        kagg[e["name"][:70]][0] += e["dur"] / 1e3
        kagg[e["name"][:70]][1] += 1
    busy = sum(v[0] for v in kagg.values())
    print(f"\ndevice busy {busy:.1f} ms over {wall:.1f} ms wall ({100 * busy / wall:.0f}%), "
          f"{sum(v[1] for v in kagg.values())} kernels")
    print("\n| device kernel | ms | % busy | count |\n|---|---|---|---|")
    for k, (ms, n) in sorted(kagg.items(), key=lambda kv: -kv[1][0])[:a.top]:
        print(f"| `{k}` | {ms:.1f} | {100 * ms / max(busy, 1e-9):.1f} | {n} |")


if __name__ == "__main__":
    main()
