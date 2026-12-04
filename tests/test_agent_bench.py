"""scripts/agent_bench.py: how sessions grow, that they share no prefix, sticky routing, the metrics math, budgets,
errors and exit codes, against a fake streaming vLLM (a token per word, a prefix cache per cache_salt). Stdlib only."""
import http.server
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
MODEL = os.environ.get("MODEL", "/lus/flare/projects/ModCon/ogokdemir/models/Ergo")
spec = importlib.util.spec_from_file_location("agent_bench", SCRIPTS / "agent_bench.py")
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)


# ------------------------------------------------------------------------------------------------- pure functions

def test_levels_and_gaps_parse_and_bad_ones_are_refused():
    assert ab.parse_levels("8,16, 32 64") == [8, 16, 32, 64]   # spaces too: qsub -v cannot pass commas
    assert ab.parse_gap("2-10") == (2.0, 10.0) and ab.parse_gap("5") == (5.0, 5.0) and ab.parse_gap("0:0.5") == (0, .5)
    for bad in ("", "0", "8,-1"):
        with pytest.raises(ValueError):
            ab.parse_levels(bad)
    for bad in ("10-2", "1-2-3"):
        with pytest.raises(ValueError):
            ab.parse_gap(bad)


METRICS = """\
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="ergo"} 0.25
vllm:kv_cache_usage_perc{engine="1",model_name="ergo"} 0.5
vllm:num_requests_running{engine="0",model_name="ergo"} 3.0
vllm:num_requests_running{engine="1",model_name="ergo"} 4.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="ergo",reason="capacity"} 9.0
vllm:num_requests_waiting{engine="0",model_name="ergo"} 2.0
vllm:num_preemptions_total{engine="0",model_name="ergo"} 1.0
vllm:num_preemptions_created{engine="0",model_name="ergo"} 1.7649e+09
vllm:prefix_cache_queries_total{engine="0",model_name="ergo"} 1000.0
vllm:prefix_cache_hits_total{engine="0",model_name="ergo"} 750.0
vllm:external_prefix_cache_hits_total{engine="0",model_name="ergo"} 5.0
vllm:generation_tokens_total{engine="0",model_name="ergo"} 4.2e+03
vllm:prompt_tokens_total{engine="0",model_name="ergo"} 900.0
vllm:prompt_tokens_cached_total{engine="0",model_name="ergo"} 600.0
vllm:prompt_tokens_cached_created{engine="0",model_name="ergo"} 1.7649e+09
"""


def test_metrics_combine_engines_and_ignore_lookalikes():
    m = ab.parse_metrics(METRICS)
    assert m["kv"] == 0.5 and m["running"] == 7 and m["waiting"] == 2   # KV: the fullest engine; counts: summed
    assert (m["preemptions"], m["queries"], m["hits"], m["generated"]) == (1, 1000, 750, 4200)
    assert (m["prompt"], m["cached"]) == (900, 600)
    assert ab.parse_metrics("") == dict.fromkeys(m)   # not exported: None, not an error


def sample(kv=None, running=None, waiting=None, preemptions=None, hits=None, queries=None, generated=None,
           prompt=None, cached=None):
    return {"kv": kv, "running": running, "waiting": waiting, "preemptions": preemptions, "hits": hits,
            "queries": queries, "generated": generated, "prompt": prompt, "cached": cached}


def test_window_metrics_gauges_counters_and_hit_rate():
    samples = [(0.0, sample(0.1, 1, 0, 2, 100, 1000, 10, 800, 100)),
               (1.0, sample(0.2, 4, 0, 2, 150, 1200, 20, 900, 150)),   # the last at or before the window: the base
               (2.0, sample(0.6, 8, 3, 3, 400, 1600, 50, 1000, 200)),
               (2.5, None),                                             # a failed poll is skipped
               (3.0, sample(0.4, 6, 1, 5, 950, 2200, 90, 1400, 550)),
               (9.0, sample(0.9, 9, 9, 9, 9999, 9999, 999, 9999, 9999))]  # after the window
    w = ab.window_metrics(samples, 1.5, 3.0)
    assert w["samples"] == 2 and w["kv_mean"] == pytest.approx(0.5) and w["kv_peak"] == 0.6
    assert (w["running_mean"], w["running_peak"], w["waiting_peak"]) == (7, 8, 3)
    assert (w["preemptions"], w["hits"], w["queries"], w["generated"]) == (3, 800, 1000, 70)
    assert (w["prompt"], w["cached"]) == (500, 400)
    assert w["hit_rate"] == pytest.approx(0.8)          # cached per prompt token: (550 - 150) / (1400 - 900)
    assert w["lookup_hit_rate"] == pytest.approx(0.8)   # per lookup: (950 - 150) / (2200 - 1200)
    quiet = ab.window_metrics([(0.0, sample(hits=5, queries=10, prompt=10, cached=5)),
                               (1.0, sample(hits=5, queries=10, prompt=10, cached=5))], 0.5, 1)
    assert quiet["hit_rate"] is None and quiet["lookup_hit_rate"] is None   # no request in the window: no rate
    reset = ab.window_metrics([(0.0, sample(preemptions=7)), (1.0, sample(preemptions=2))], 0.5, 1.0)
    assert reset["preemptions"] == 0   # a counter that went down (a restarted server) is not a negative count
    assert ab.window_metrics([], 0, 1)["kv_peak"] is None


def test_counters_need_two_samples_to_count_an_increase():
    """A single sample, in the window or on its start, with none before it measures no interval (a short --once level,
    a long --metrics-interval, failed polls): the counters are unknown, not zero."""
    for t in (1.0, 0.5):
        one = ab.window_metrics([(t, sample(0.5, 2, 0, 3, 50, 100, 40, 100, 50))], 0.5, 2.0)
        assert one["samples"] == 1 and one["kv_peak"] == 0.5   # a gauge's sample still counts
        assert all(one[k] is None for k in ab.COUNTERS) and one["hit_rate"] is None, one


def test_endpoints_combine_into_one_view():
    a = {**dict.fromkeys(("kv_mean", "running_mean", "waiting_mean", "preemptions")), "kv_peak": 0.5,
         "running_peak": 8, "waiting_peak": 1, "hits": 80, "queries": 100, "generated": 10, "prompt": 100,
         "cached": 90, "samples": 3}
    b = {**a, "kv_peak": 0.75, "running_peak": 4, "hits": 20, "queries": 100, "preemptions": 2, "prompt": 300,
         "cached": 110}
    m = ab.combine([a, b])
    assert m["kv_peak"] == 0.75 and m["running_peak"] == 12 and m["preemptions"] == 2   # peaks: summed
    assert m["hit_rate"] == 0.5 and m["lookup_hit_rate"] == 0.5 and m["kv_mean"] is None


def test_percentiles_interpolate_between_order_statistics():
    xs = [5, 1, 4, 2, 3]
    assert (ab.pct(xs, 0), ab.pct(xs, 0.5), ab.pct(xs, 1), ab.pct(xs, 0.9)) == (1, 3, 5, pytest.approx(4.6))
    assert ab.pct([], 0.5) is None and ab.pct([7], 0.99) == 7
    d = ab.dist([2.0, None, 4.0])
    assert d["n"] == 2 and d["mean"] == 3 and d["p50"] == 3 and d["p99"] == pytest.approx(3.98)


def test_aggregate_tokens_count_only_the_part_of_a_turn_inside_the_window():
    recs = [{"status": "ok", "t": 0.0, "ttft_s": 1.0, "last_s": 5.0, "completion_tokens": 40},   # 1..5 s, 10/s
            {"status": "ok", "t": 3.0, "ttft_s": 0.0, "last_s": 0.0, "completion_tokens": 7},    # one chunk at 3 s
            {"status": "cut", "t": 1.0, "ttft_s": 1.0, "last_s": 3.0, "completion_tokens": 6},   # 2..4 s when cut
            {"status": "cut", "t": 0.0}, {"status": "error", "t": 0.0}]                          # nothing streamed
    assert ab.window_tokens(recs, 2.0, 4.0) == pytest.approx(20 + 7 + 6)
    assert ab.window_tokens(recs, 6.0, 9.0) == 0


def test_reply_splits_tokens_into_reasoning_and_reply_by_the_running_count():
    r = ab.Reply(thinking=True)
    feed = [({"choices": [{"delta": {"role": "assistant", "content": ""}}], "usage": {"completion_tokens": 0}}, 0.1),
            ({"choices": [{"delta": {"reasoning": "let me"}}], "usage": {"completion_tokens": 2}}, 1.0),   # 2 at once
            ({"choices": [{"delta": {"reasoning": "look"}}], "usage": {"completion_tokens": 3}}, 1.1),
            ({"choices": [{"delta": {"reasoning": "ok", "content": "Done"}}], "usage": {"completion_tokens": 5}}, 1.2),
            ({"choices": [{"delta": {"content": " here"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 6}},
             1.5),
            ({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 7}, "metrics": {"queue_time_ms": 4}},
             1.6)]
    for ev, t in feed:
        r.feed(ev, t)
    r.finalize(1.7)
    assert r.first_chunk == 0.1 and r.ttft == 1.0 and r.first_tokens == 2 and r.last == 1.5   # TTFT: text, not role
    assert r.split == {"reasoning": 4, "reply": 3}   # the merged chunk split 1:1 by characters; the end token: reply
    assert r.reasoning_text == "let melookok" and r.content_text == "Done here" and r.finish == "stop"
    assert r.server == {"queue_time_ms": 4} and r.continuous
    plain = ab.Reply(thinking=True)   # a server without continuous usage stats
    plain.feed({"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]}, 0.5)
    plain.feed({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 1}}, 0.6)
    plain.finalize(0.7)
    assert not plain.continuous and plain.first_tokens is None
    with pytest.raises(RuntimeError, match="error in stream"):
        ab.Reply(True).feed({"error": {"message": "engine died"}}, 0.1)


def test_tool_calls_are_assembled_and_bad_arguments_repaired():
    r = ab.Reply(thinking=False)
    for d in ({"tool_calls": [{"index": 0, "id": "c0", "type": "function", "function": {"name": "Read"}}]},
              {"tool_calls": [{"index": 0, "function": {"arguments": '{"file_path": '}}]},
              {"tool_calls": [{"index": 0, "function": {"arguments": '"/a.py"}'}}]},
              {"tool_calls": [{"index": 1, "function": {"name": "Bash", "arguments": "{not json"}}]},
              {"tool_calls": [{"index": 2, "function": {"name": "Grep", "arguments": "[1, 2]"}}]},
              {"tool_calls": [{"index": 3, "function": {"arguments": "{}"}}]}):   # no name: dropped
        r.feed({"choices": [{"delta": d}]}, 0.1)
    calls, bad = r.tool_calls("call-x")
    assert [(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls] == [
        ("c0", "Read", {"file_path": "/a.py"}), ("call-x-1", "Bash", {}), ("call-x-2", "Grep", {})]
    assert bad == 3


def args(**kw):
    base = dict(seed=7, prefix_tokens=4000, tool_tokens=2000, tool_spread=0.5, shared_system=False, model="ergo",
                max_tokens=256, reasoning_tokens=1024, thinking=True, temperature=1.0, top_p=0.99,
                history_reasoning="keep")
    return SimpleNamespace(**{**base, **kw})


def test_sessions_differ_from_their_first_token_and_keep_one_salt():
    a = args()
    sessions = [ab.Session(a, level, slot, gen, None, "run1") for level, slot, gen in
                [(8, 0, 0), (8, 1, 0), (8, 0, 1), (16, 0, 0)]]
    systems = [s.messages[0]["content"] for s in sessions]
    assert len({x[:18] for x in systems}) == len(sessions)   # "Session <8 hex>:": the first block differs
    assert len({s.salt for s in sessions}) == len(sessions) and all(s.salt.startswith("run1:") for s in sessions)
    again = ab.Session(a, 8, 0, 0, None, "run2")   # the same seed: the same text, but a new run's salt
    assert again.messages == sessions[0].messages and again.salt != sessions[0].salt
    assert sessions[0].body()["cache_salt"] == sessions[0].salt
    shared = [ab.Session(args(shared_system=True), 8, slot, 0, None, "run1") for slot in range(3)]
    assert len({s.messages[0]["content"] for s in shared}) == 1 and len({s.salt for s in shared}) == 1
    assert len({s.messages[1]["content"][:30] for s in shared}) == 3   # the session starts with the user message


def test_sizes_follow_the_targets_by_the_character_estimate():
    """Without the tokenizer: the generators hit their character budgets (the real token counts: next test)."""
    a = args()
    for slot in range(4):
        s = ab.Session(a, 8, slot, 0, None, "r")
        assert abs(ab.prefix_estimate(s.messages) - 4000) < 200
    rng = random.Random(1)
    ident = ab.Identity(rng)
    kinds = {"Read": "code", "Edit": "code", "Grep": "grep", "Glob": "paths", "WebFetch": "docs", "Bash": "log"}
    for name, kind in kinds.items():
        n = len(ab.tool_output(rng, ident, name, {}, 2000)) / ab.CPT[kind]
        assert 1900 < n < 2400, (name, n)


def test_sizes_with_the_real_tokenizer():
    """The prefix and every tool's output, as Ergo's renderer and tokenizer count them, are near their targets."""
    pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
    if not os.path.isfile(f"{MODEL}/tokenizer.model"):
        pytest.skip(f"needs {MODEL}/tokenizer.model")
    from vllm_ergo_xpu.renderer import encode_ergo_messages
    from vllm_ergo_xpu.tokenizer import ErgoTokenizer

    tok = ErgoTokenizer.from_pretrained(MODEL)
    for shared in (False, True):
        for target in (4000, 8000):
            a = args(prefix_tokens=target, shared_system=shared)
            n = [len(encode_ergo_messages(ab.Session(a, 8, i, 0, None, "r").messages, tok, tools=ab.TOOLS))
                 for i in range(4)]
            assert all(abs(x / target - 1) < 0.08 for x in n), (target, shared, n)
    rng = random.Random(1)
    ident = ab.Identity(rng)
    calls = [("Read", {"file_path": "/w/parser.py"}), ("Grep", {}), ("Glob", {}), ("Edit", {}), ("WebFetch", {}),
             ("Bash", {"command": "git diff"}), ("Bash", {"command": "git log -20"}), ("Bash", {}), ("TodoWrite", {})]
    for name, arguments in calls:
        n = len(tok.encode(ab.tool_output(rng, ident, name, arguments, 2000), add_special_tokens=False))
        assert 0.9 < n / 2000 < 1.2, (name, arguments, n)
    n = len(tok.encode(ab.followup(rng, ident, 2000), add_special_tokens=False))
    assert 0.9 < n / 2000 < 1.2, n


# ------------------------------------------------------------------------------------------------ the fake server

def render(body):
    """The fake's tokens: a word per token, in the Ergo renderer's order (system text, tools, then the turns)."""
    out = []
    for i, m in enumerate(body["messages"]):
        out += [m["role"], *(m.get("content") or "").split(), *(m.get("reasoning") or "").split()]
        for c in m.get("tool_calls") or []:
            out += [c["function"]["name"], *c["function"]["arguments"].split()]
        if i == 0 and body.get("tools"):
            out += json.dumps(body["tools"]).split()
    return out


class FakeVllm(http.server.BaseHTTPRequestHandler):
    """Enough of vLLM for agent_bench. Streamed chat answers `reasoning` words of reasoning (thinking on), then
    either `content` words or one call of `tool` (with `tool_args`), as vLLM's parsers stream them, with continuous
    usage stats when asked, `delay` s before the first token and `itl` s between tokens, and stops at max_tokens.
    It keeps one prefix cache per cache_salt (the last prompt; `evict` empties it before each request): cached_tokens
    and the /metrics counters come from it. Like vLLM's, its prompt and cached-prompt counters count each request once,
    while its prefix-cache lookup counters count every request a second time, as a miss: vLLM looks a request up again
    at each step it waits for KV space. `metrics` is the per-request timing block of the final usage chunk.
    `fail` holds the chat request numbers (from 1) that get HTTP 500; `status` fails them all. Those in `stall` get no
    answer for 20 s, as requests queued past the budget. With `whole_args`, as from Ergo's parser, a call's arguments
    come whole once generated: no chunk streams meanwhile."""

    protocol_version = "HTTP/1.0"

    def send(self, obj, ctype="application/json"):
        body = (obj if isinstance(obj, str) else json.dumps(obj)).encode()
        self.send_response(200)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        sv = self.server
        if self.path == "/v1/models":
            return self.send({"data": [{"id": "ergo", "max_model_len": sv.max_len}]})
        with sv.lock:
            text = (f'vllm:kv_cache_usage_perc{{engine="0"}} {min(1.0, sv.inflight_tokens / 1e6)}\n'
                    f'vllm:num_requests_running{{engine="0"}} {sv.running}\nvllm:num_requests_waiting{{engine="0"}} 0\n'
                    f'vllm:num_preemptions_total{{engine="0"}} {sv.preemptions}\n'
                    f'vllm:prefix_cache_queries_total{{engine="0"}} {sv.queries}\n'
                    f'vllm:prefix_cache_hits_total{{engine="0"}} {sv.hits}\n'
                    f'vllm:generation_tokens_total{{engine="0"}} {sv.generated}\n'
                    f'vllm:prompt_tokens_total{{engine="0"}} {sv.prompt}\n'
                    f'vllm:prompt_tokens_cached_total{{engine="0"}} {sv.cached}\n')
        self.send(text, "text/plain")

    def do_POST(self):
        sv = self.server
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        tokens = render(body)
        with sv.lock:
            sv.chats += 1
            number = sv.chats
            sv.requests.append({"port": sv.server_port, "body": body, "t": time.monotonic(), "tokens": len(tokens)})
            prev = [] if sv.evict else sv.cache.get(body.get("cache_salt"), [])
            hit = next((i for i, (x, y) in enumerate(zip(prev, tokens)) if x != y), min(len(prev), len(tokens)))
            sv.cache[body.get("cache_salt")] = tokens
            sv.queries, sv.hits = sv.queries + 2 * len(tokens), sv.hits + hit
            sv.prompt, sv.cached = sv.prompt + len(tokens), sv.cached + hit
        if sv.status != 200 or number in sv.fail:
            return self.send_error(sv.status if sv.status != 200 else 500)
        if number in sv.stall:
            return time.sleep(20)
        thinking = (body.get("chat_template_kwargs") or {}).get("enable_thinking", True)
        events = [("role", "")] + [("reasoning", f"r{i} ") for i in range(sv.reasoning if thinking else 0)]
        if sv.tool:
            arguments = sv.tool_args
            pieces = [arguments[i:i + 7] for i in range(0, len(arguments), 7)]
            if sv.whole_args:   # the tokens of all but the last piece are held back: "" sends no chunk
                pieces = [""] * (len(pieces) - 1) + [arguments]
            events += [("call", None)] + [("args", x) for x in pieces]
        else:
            events += [("content", f"c{i} ") for i in range(sv.content)]
        budget = body["max_tokens"]
        generated = [e for e in events if e[0] != "role"][:budget]
        finish = "length" if len(events) - 1 > budget else ("tool_calls" if sv.tool else "stop")
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        continuous = (body.get("stream_options") or {}).get("continuous_usage_stats")
        with sv.lock:
            sv.running += 1
            sv.inflight_tokens += len(tokens)
        try:
            self.chunk({"delta": {"role": "assistant", "content": ""}}, 0 if continuous else None, len(tokens))
            time.sleep(sv.delay)
            for i, (kind, text) in enumerate(generated, 1):
                if kind == "args" and not text:
                    time.sleep(sv.itl)
                    continue
                delta = {"call": {"tool_calls": [{"index": 0, "id": f"tool-{number}", "type": "function",
                                                  "function": {"name": sv.tool, "arguments": ""}}]},
                         "args": {"tool_calls": [{"index": 0, "function": {"arguments": text}}]},
                         "reasoning": {"reasoning": text}, "content": {"content": text}}[kind]
                last = i == len(generated)
                self.chunk({"delta": delta, **({"finish_reason": finish} if last else {})}, i if continuous else None,
                           len(tokens))
                time.sleep(sv.itl)
            usage = {"prompt_tokens": len(tokens), "completion_tokens": len(generated),
                     "prompt_tokens_details": {"cached_tokens": hit}}
            self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': usage, 'metrics': sv.metrics})}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            with sv.lock:
                sv.generated += len(generated)
        except (BrokenPipeError, ConnectionResetError):
            with sv.lock:
                sv.closed_by_client += 1
        finally:
            with sv.lock:
                sv.running -= 1
                sv.inflight_tokens -= len(tokens)

    def chunk(self, choice, completion, prompt):
        ev = {"choices": [{"index": 0, **choice}]}
        if completion is not None:
            ev["usage"] = {"prompt_tokens": prompt, "completion_tokens": completion}
        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
        self.wfile.flush()

    def log_message(self, *args):
        pass


def start_fake(**kw):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    server.daemon_threads = True
    defaults = dict(max_len=131072, reasoning=6, content=5, tool="Read", tool_args='{"file_path": "/workspace/a.py"}',
                    delay=0.0, itl=0.0, status=200, fail=set(), stall=set(), metrics=None, preemptions=0, evict=False,
                    whole_args=False)
    for k, v in {**defaults, **kw}.items():
        setattr(server, k, v)
    server.lock, server.requests, server.cache, server.chats = threading.Lock(), [], {}, 0
    server.running = server.inflight_tokens = server.queries = server.hits = server.generated = 0
    server.prompt = server.cached = 0
    server.closed_by_client = 0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def fake():
    servers = []

    def make(**kw):
        servers.append(start_fake(**kw))
        return servers[-1]
    yield make
    for s in servers:
        s.shutdown()
        s.server_close()


QUICK = ["--tool-tokens", "300", "--gap", "0-0.02", "--warmup", "0", "--grace", "1", "--metrics-interval", "0.05",
         "--settle", "2", "--seed", "11"]


def bench(tmp_path, servers, *extra, timeout=120, jit=False):
    """agent_bench.py against the fake server(s): (the process, the JSONL rows by kind)."""
    out = tmp_path / "agent.jsonl"
    urls = ",".join(f"127.0.0.1:{s.server_port}" for s in servers)
    args = [*QUICK, *([] if jit else ["--no-jit-warmup"]), *extra]
    r = subprocess.run([sys.executable, str(SCRIPTS / "agent_bench.py"), urls, "--out", str(out), *args],
                       capture_output=True, text=True, timeout=timeout)
    rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    kinds = {}
    for row in rows:
        kinds.setdefault(row["kind"], []).append(row)
    return r, kinds


def chats_of(server, salt):
    return [q for q in server.requests if q["body"]["cache_salt"] == salt]


# ----------------------------------------------------------------------------------------------------- end to end

def test_each_turn_extends_the_last_by_the_reply_and_the_tool_results(fake, tmp_path):
    srv = fake()
    r, rows = bench(tmp_path, [srv], "--levels", "2", "--turns", "4", "--once", "--budget", "60")
    assert r.returncode == 0, r.stdout + r.stderr
    turns = rows["turn"]
    assert sorted((t["slot"], t["turn"]) for t in turns) == [(s, t) for s in (0, 1) for t in (1, 2, 3, 4)]
    assert all(t["status"] == "ok" and t["phase"] == "measured" and t["level_index"] == 0 for t in turns)
    assert [t.get("session_end") for t in turns if t["turn"] == 4] == ["turns", "turns"]
    by_turn = {(t["session"], t["turn"]): t for t in turns}
    salts = {q["body"]["cache_salt"] for q in srv.requests}
    assert len(salts) == 2   # one per session, the same on every turn
    sizes = []
    for salt in salts:
        qs, session = chats_of(srv, salt), salt.split(":")[1]   # the salt is <run nonce>:<session id>
        assert len(qs) == 4
        for i, (before, after) in enumerate(zip(qs, qs[1:]), 1):
            m0, m1 = before["body"]["messages"], after["body"]["messages"]
            assert m1[:len(m0)] == m0   # the history is reused: the next prompt extends this one
            reply, results = m1[len(m0)], m1[len(m0) + 1:]
            assert reply["role"] == "assistant" and reply["reasoning"] == "".join(f"r{i} " for i in range(6))
            call = reply["tool_calls"][0]
            assert call["function"] == {"name": "Read", "arguments": json.dumps({"file_path": "/workspace/a.py"})}
            assert [m["role"] for m in results] == ["tool"] and results[0]["tool_call_id"] == call["id"]
            assert after["tokens"] - before["tokens"] == len(render({"messages": [reply, *results]}))
            drawn = by_turn[(session, i)]["tool_tokens_next"]   # the result is about the size drawn for it
            sizes.append(drawn)
            assert abs(len(results[0]["content"]) / ab.CPT["code"] / drawn - 1) < 0.15, (drawn, results[0])
    assert all(150 <= x <= 450 for x in sizes) and len(set(sizes)) > 1   # 300 tokens +-50%, varying
    for t in turns:
        assert t["completion_tokens"] == 6 + 1 + 5 and t["reasoning_tokens"] == 6 and t["reply_tokens"] == 6
        assert t["tool_calls"] == 1 and t["tools"] == ["Read"] and t["finish_reason"] == "tool_calls"
        if t["turn"] > 1:   # the fake's prefix cache holds the session's previous prompt
            assert t["cached_tokens"] == by_turn[(t["session"], t["turn"] - 1)]["prompt_tokens"]
            assert t["prompt_tokens"] > t["cached_tokens"]
    level = rows["level"][0]
    later = [t for t in turns if t["turn"] > 1]
    assert level["turn_hit_rate"] == pytest.approx(sum(t["cached_tokens"] for t in later)
                                                   / sum(t["prompt_tokens"] for t in later))
    assert level["turns_ok"] == 8 and level["sessions"] == 2 and level["sessions_ended"]["turns"] == 2
    assert level["prefix_lost"] == 0 and level["queue_s"]["n"] == 0   # no per-request timings from this server
    assert rows["meta"][0]["seed"] == 11 and rows["metrics"]


def test_turns_that_lost_their_prefix_and_queue_times_are_counted(fake, tmp_path):
    srv = fake(evict=True, metrics={"queue_time_ms": 250.0, "time_to_first_token_ms": 40.0, "mean_itl_ms": 9.0})
    r, rows = bench(tmp_path, [srv], "--levels", "2", "--turns", "3", "--once", "--budget", "30")
    assert r.returncode == 0, r.stdout + r.stderr
    level = rows["level"][0]
    assert level["prefix_lost"] == 4 and level["turn_hit_rate"] == 0   # every later turn re-prefilled its context
    assert level["queue_s"]["n"] == 6 and level["queue_s"]["p90"] == pytest.approx(0.25)
    assert all(t["server"] == {"queue_time_ms": 250.0, "time_to_first_token_ms": 40.0, "mean_itl_ms": 9.0,
                               "generation_time_ms": None} for t in rows["turn"])


def test_turns_cut_before_their_cache_hit_and_queue_time_came_are_counted_apart(fake, tmp_path):
    """A later turn cut at the budget never reports its cached tokens nor its queue time. Left out silently, the
    slowest turns would let "lost" and the queue times look healthy: they are counted beside them, and "lost" is
    printed as the lower bound it then is."""
    srv = fake(stall={3}, metrics={"queue_time_ms": 100.0})   # the third turn is still queued at the budget
    r, rows = bench(tmp_path, [srv], "--levels", "1", "--turns", "3", "--once", "--budget", "2.5")
    assert r.returncode == 0, r.stdout + r.stderr
    level = rows["level"][0]
    assert (level["turns_ok"], level["cut"], level["prefix_lost"], level["prefix_lost_censored"]) == (2, 1, 0, 1)
    assert level["queue_s"]["n"] == 2 and level["queue_s"]["censored"] == 1
    lines = r.stdout.splitlines()
    assert lines[lines.index(ab.HEADER) + 1].split()[15] == "≥0"   # lost


def test_bodies_are_streamed_agent_requests_with_thinking_on_by_default(fake, tmp_path):
    srv = fake()
    r, _ = bench(tmp_path, [srv], "--levels", "1", "--turns", "1", "--once", "--budget", "30")
    assert r.returncode == 0, r.stdout + r.stderr
    body = srv.requests[0]["body"]
    assert body["stream"] and body["stream_options"] == {"include_usage": True, "continuous_usage_stats": True}
    assert body["chat_template_kwargs"] == {"enable_thinking": True} and body["max_tokens"] == 256 + 1024
    assert (body["temperature"], body["top_p"]) == (1.0, 0.99) and [t["function"]["name"] for t in body["tools"]] == [
        "Bash", "Read", "Write", "Edit", "Glob", "Grep", "LS", "TodoWrite", "WebFetch"]
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["messages"][0]["content"].startswith("Session ")


def test_thinking_off_and_dropped_reasoning(fake, tmp_path):
    srv = fake(tool=None)
    r, rows = bench(tmp_path, [srv], "--levels", "1", "--turns", "2", "--once", "--budget", "30", "--no-thinking")
    assert r.returncode == 0, r.stdout + r.stderr
    first, second = (q["body"] for q in srv.requests)
    assert first["chat_template_kwargs"] == {"enable_thinking": False} and first["max_tokens"] == 256
    reply, followup = second["messages"][2:]
    assert reply == {"role": "assistant", "content": "".join(f"c{i} " for i in range(5))}   # no tool call
    assert followup["role"] == "user" and "Please continue" in followup["content"]   # command output instead
    assert rows["turn"][0]["reasoning_tokens"] == 0 and rows["turn"][0]["tool_calls"] == 0
    srv2 = fake()
    r, _ = bench(tmp_path, [srv2], "--levels", "1", "--turns", "2", "--once", "--budget", "30",
                 "--history-reasoning", "drop")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "reasoning" not in srv2.requests[1]["body"]["messages"][2]


def test_sessions_stick_to_their_endpoint(fake, tmp_path):
    a, b = fake(), fake()
    r, rows = bench(tmp_path, [a, b], "--levels", "4", "--turns", "3", "--once", "--budget", "60")
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(a.requests) == len(b.requests) == 6   # two sessions of three turns each
    for srv in (a, b):
        for salt in {q["body"]["cache_salt"] for q in srv.requests}:
            assert len(chats_of(srv, salt)) == 3   # every turn of a session went to the same endpoint
    assert {(t["slot"], t["endpoint"]) for t in rows["turn"]} == {(0, 0), (1, 1), (2, 0), (3, 1)}
    assert {m["endpoint"] for m in rows["metrics"]} == {0, 1}
    level = rows["level"][0]
    assert len(level["metrics_per_endpoint"]) == 2 and level["metrics"]["queries"] is not None


def test_a_session_ends_before_its_prompt_would_pass_the_context_limit(fake, tmp_path):
    srv = fake(max_len=7000)
    r, rows = bench(tmp_path, [srv], "--levels", "1", "--turns", "50", "--once", "--budget", "60",
                    "--tool-tokens", "800", "--max-tokens", "64", "--reasoning-tokens", "64")
    assert r.returncode == 0, r.stdout + r.stderr
    turns = rows["turn"]
    assert 1 < len(turns) < 50 and turns[-1]["session_end"] == "context"
    assert all(q["tokens"] + q["body"]["max_tokens"] <= 7000 for q in srv.requests)


def test_replies_cut_at_max_tokens_inside_reasoning_count_as_starved(fake, tmp_path):
    srv = fake(reasoning=40)
    r, rows = bench(tmp_path, [srv], "--levels", "1", "--turns", "1", "--once", "--budget", "30",
                    "--max-tokens", "10", "--reasoning-tokens", "10")
    assert r.returncode == 0, r.stdout + r.stderr
    t = rows["turn"][0]
    assert t["finish_reason"] == "length" and t["starved"] and t["completion_tokens"] == 20
    assert rows["level"][0]["starved"] == 1


def test_the_budget_cuts_turns_in_flight_and_their_latency_still_counts(fake, tmp_path):
    srv = fake(content=200, itl=0.05, tool=None)   # every reply takes ~10 s
    t0 = time.monotonic()
    r, rows = bench(tmp_path, [srv], "--levels", "3", "--budget", "2.5", "--grace", "1")
    took = time.monotonic() - t0
    assert r.returncode == 1, r.stdout + r.stderr   # nothing finished: no turn measured
    assert "NO TURN MEASURED at level(s) [3]" in r.stdout
    assert took < 10, took   # the level stopped at its budget, not when the replies would have ended
    turns = rows["turn"]
    assert [t["status"] for t in turns] == ["cut"] * 3 and all(t["phase"] == "measured" for t in turns)
    assert all(20 < t["completion_tokens"] < 60 for t in turns)   # ~50 streamed in the ~2.5 s before the cut
    assert all(15 < t["decode_tok_s"] < 25 and t["prompt_tokens"] > 1000 for t in turns)   # 20 tok/s, so far
    level = rows["level"][0]
    assert level["cut"] == 3 and level["cut_before_first_token"] == 0 and level["turns_ok"] == 0
    assert level["ttft"]["n"] == 3 and level["decode"]["n"] == 3   # censored turns still tell TTFT and speed
    assert level["completion_mean"] is None and level["wall_s"] < 4   # but not their length
    assert level["agg_tok_s"] > 30   # every token came from turns cut at the end
    for _ in range(50):   # the server sees the client go away (vLLM then aborts the request)
        if srv.closed_by_client == 3:
            break
        time.sleep(0.1)
    assert srv.closed_by_client == 3


def test_turns_cut_before_their_first_token_bound_the_ttft_from_below(fake, tmp_path):
    """A request still queued at the budget is a right-censored TTFT: it counts at its wait so far, and the statistics
    it could raise are lower bounds. Left out, the slowest turns would make the tail look better under overload."""
    srv = fake(stall={4})   # three answer at once, the fourth waits past the budget
    r, rows = bench(tmp_path, [srv], "--levels", "4", "--turns", "1", "--once", "--budget", "2.5")
    assert r.returncode == 0, r.stdout + r.stderr
    (cut,) = [t for t in rows["turn"] if t["status"] == "cut"]
    assert "ttft_s" not in cut and 2 < cut["ttft_censored_s"] < 3   # from its request to the cut
    level, ttft = rows["level"][0], rows["level"][0]["ttft"]
    assert level["cut_before_first_token"] == ttft["censored"] == 1 and ttft["n"] == 4
    assert ttft["lower_bound"] == ["mean", "p90", "p99"] and ttft["p99"] > 2 > ttft["p50"]   # p50: among the answered
    lines = r.stdout.splitlines()
    p50, p90, p99 = lines[lines.index(ab.HEADER) + 1].split()[6:9]
    assert not p50.startswith("≥") and p90.startswith("≥") and p99.startswith("≥")


def test_a_tool_call_cut_while_its_arguments_are_held_back_censors_its_decode_speed(fake, tmp_path):
    """Ergo's parser sends a call's arguments whole, once complete: while they are generated nothing streams, so a turn
    cut then generated tokens its last chunk did not count. Its decode speed so far is unknown, and left out."""
    srv = fake(reasoning=2, tool_args=json.dumps({"command": "x" * 300}), whole_args=True, itl=0.1)
    r, rows = bench(tmp_path, [srv], "--levels", "1", "--turns", "1", "--once", "--budget", "2.5")
    (t,) = rows["turn"]
    assert t["status"] == "cut" and t["completion_tokens"] == 3 and "ttft_s" in t   # 2 of reasoning, the call's name
    assert t["decode_censored"] and t["decode_tok_s"] is None
    decode = rows["level"][0]["decode"]
    assert decode["n"] == 0 and decode["censored"] == 1


def test_turns_of_the_warmup_and_the_grace_keep_the_load_but_are_not_measured(fake, tmp_path):
    srv = fake(tool=None, content=3)
    r, rows = bench(tmp_path, [srv], "--levels", "2", "--turns", "100", "--budget", "4", "--warmup", "1.5",
                    "--gap", "0.2-0.3")
    assert r.returncode == 0, r.stdout + r.stderr
    turns, level = rows["turn"], rows["level"][0]
    phase = {"warmup": [], "measured": [], "grace": []}
    for t in turns:
        phase[t["phase"]].append(t)
    assert all(t["t"] < 1.5 for t in phase["warmup"]) and all(1.5 <= t["t"] < 3 for t in phase["measured"])
    assert all(3 <= t["t"] < 4 for t in phase["grace"]) and all(phase.values())   # turns go on starting in the grace
    assert (level["turns_warmup"], level["turns_grace"]) == (len(phase["warmup"]), len(phase["grace"]))
    assert level["turns_ok"] == sum(t["status"] == "ok" for t in phase["measured"]) > 0
    assert level["window_s"] == [1.5, 4] and level["measured_starts_s"] == [1.5, 3]
    assert level["agg_tok_s"] > 0 and level["metrics"]["samples"] > 20


def test_the_hit_rate_counts_each_request_once(fake, tmp_path):
    """hit% is cached prompt tokens over prompt tokens. The lookup counters, which vLLM bumps again while a request
    waits for KV space (the fake: once more, as a miss), are kept apart."""
    srv = fake(delay=0.3)   # every request outlives a few polls, so the window sees all of them
    r, rows = bench(tmp_path, [srv], "--levels", "2", "--turns", "3", "--once", "--budget", "30")
    assert r.returncode == 0, r.stdout + r.stderr
    m, turns = rows["level"][0]["metrics"], rows["turn"]
    expected = sum(t["cached_tokens"] for t in turns) / sum(t["prompt_tokens"] for t in turns)
    assert 0.3 < expected < 1 and m["hit_rate"] == pytest.approx(expected)
    assert m["lookup_hit_rate"] == pytest.approx(expected / 2)


def test_a_repeated_level_gets_sessions_and_salts_of_its_own(fake, tmp_path):
    srv = fake()
    r, rows = bench(tmp_path, [srv], "--levels", "1,1", "--turns", "2", "--once", "--budget", "30")
    assert r.returncode == 0, r.stdout + r.stderr
    assert [(x["level"], x["key"], x["level_index"]) for x in rows["level"]] == [(1, "1", 0), (1, "1#2", 1)]
    first = [q for q in srv.requests if q["body"]["messages"][-1]["role"] == "user" and len(q["body"]["messages"]) == 2]
    assert len(first) == 2 and first[0]["body"]["cache_salt"] != first[1]["body"]["cache_salt"]
    assert first[0]["body"]["messages"] != first[1]["body"]["messages"]
    assert [t["cached_tokens"] for t in rows["turn"] if t["turn"] == 1] == [0, 0]   # nothing from the first level
    assert {t["session"] for t in rows["turn"]} == {"1.0.0", "1#2.0.0"}


def test_a_level_that_starts_before_the_server_went_idle_is_marked_unsettled(fake, tmp_path):
    """A cut request can go on in the server (here: it waits 6 s for its first token). Still running when --settle
    runs out, it loads the next level, which is marked so."""
    srv = fake(delay=6)
    r, rows = bench(tmp_path, [srv], "--levels", "1,1", "--turns", "1", "--once", "--budget", "1.5", "--settle", "1")
    assert [x["settled"] for x in rows["level"]] == [True, False]
    lines = r.stdout.splitlines()
    head = lines.index(ab.HEADER)
    assert not lines[head + 1].endswith("UNSETTLED") and lines[head + 2].endswith("UNSETTLED")


def test_levels_and_the_jit_warmup_are_on_the_run_clock(fake, tmp_path):
    srv = fake()
    r, rows = bench(tmp_path, [srv], "--levels", "1,2", "--turns", "1", "--once", "--budget", "30", jit=True)
    assert r.returncode == 0, r.stdout + r.stderr
    (jit,) = rows["jit"]
    assert jit["endpoint"] == 0 and jit["s"] >= 0 and "error" not in jit
    t0 = [x["t0"] for x in rows["level"]]
    assert jit["t"] < t0[0] < t0[1]   # metrics rows' t is on the same clock
    assert rows["metrics"][0]["t"] < t0[1] < rows["metrics"][-1]["t"]


def test_an_internal_error_fails_its_session_and_shows(fake, tmp_path, monkeypatch, capsys):
    """A bug in this script (here: the tool output) is an error row, not a slot that silently stops."""
    def broken(*args, **kwargs):
        raise RuntimeError("generator bug")
    monkeypatch.setattr(ab, "tool_output", broken)
    srv = fake()
    out = tmp_path / "agent.jsonl"
    code = ab.main([f"127.0.0.1:{srv.server_port}", "--out", str(out), *QUICK, "--no-jit-warmup", "--levels", "2",
                    "--turns", "3", "--once", "--budget", "30"])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    errors = [x for x in rows if x["kind"] == "turn" and x["status"] == "error"]
    assert code == 1 and len(errors) == 2 and all("internal RuntimeError: generator bug" in x["error"] for x in errors)
    assert "2 errors" in capsys.readouterr().out


def test_a_failed_turn_is_recorded_the_rest_go_on_and_the_run_exits_1(fake, tmp_path):
    srv = fake(fail={2})
    r, rows = bench(tmp_path, [srv], "--levels", "2", "--turns", "3", "--once", "--budget", "30")
    assert r.returncode == 1, r.stdout + r.stderr
    status = [t["status"] for t in rows["turn"]]
    assert status.count("error") == 1 and status.count("ok") == 3   # the failed session ends; the other finishes
    err = next(t for t in rows["turn"] if t["status"] == "error")
    assert "HTTP 500" in err["error"] and err["session_end"] == "error"
    assert rows["level"][0]["errors"] == 1 and "HTTP 500" in rows["level"][0]["errors_first"][0]
    assert "1 errors" in r.stdout


def test_a_dead_server_stops_the_run_instead_of_failing_every_turn(fake, tmp_path):
    srv = fake(status=503)
    r, rows = bench(tmp_path, [srv], "--levels", "2,4", "--budget", "30")
    assert r.returncode == 1
    level = rows["level"]
    assert len(level) == 1 and level[0]["aborted"] and level[0]["errors"] >= 10 and level[0]["wall_s"] < 15
    assert "the remaining levels are skipped" in r.stdout and "1/2 levels" in r.stdout


def test_a_level_line_and_the_breakdowns_are_printed(fake, tmp_path):
    srv = fake(tool=None)
    r, rows = bench(tmp_path, [srv], "--levels", "1,2", "--turns", "2", "--once", "--budget", "30")
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    head = lines.index(ab.HEADER)
    assert lines[head + 1].split()[:2] == ["1", "2"] and lines[head + 2].split()[:2] == ["2", "4"]
    assert any(x.startswith("sessions  context") for x in lines) and any(x.startswith("sessions  turn ") for x in lines)
    assert lines[-1].startswith("agent_bench: 2/2 levels, 6 turns measured, 0 errors, 0 cut")
    assert [s["level"] for s in rows["level"]] == [1, 2]


def test_the_endpoint_and_prefix_must_be_usable(fake, tmp_path):
    r = subprocess.run([sys.executable, str(SCRIPTS / "agent_bench.py"), "127.0.0.1:9", "--no-jit-warmup"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "cannot read http://127.0.0.1:9/v1/models" in r.stderr
    srv = fake(max_len=4096)
    r, _ = bench(tmp_path, [srv], "--levels", "1")
    assert r.returncode == 1 and "do not fit the context limit 4096" in r.stderr and not srv.requests
    r, _ = bench(tmp_path, [srv], "--levels", "1", "--prefix-tokens", "500")
    assert r.returncode == 1 and "below the fixed part of the prefix" in r.stderr


@pytest.mark.parametrize("bad, message", [(["--levels", "0"], "levels must be positive"),
                                          (["--gap", "5-1"], "--gap must be MIN-MAX"),
                                          (["--warmup", "300", "--grace", "300"], "less than --budget"),
                                          (["--tool-spread", "1"], "--tool-spread"),
                                          ([], "give at least one endpoint")])
def test_bad_arguments_are_usage_errors(bad, message):
    url = [] if message.startswith("give") else ["127.0.0.1:9"]
    r = subprocess.run([sys.executable, str(SCRIPTS / "agent_bench.py"), *url, *bad], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 2 and message in r.stderr and "Traceback" not in r.stderr


def test_a_level_line_keeps_its_columns_without_metrics():
    """A server without /metrics (or a level with no turn) prints dashes as wide as the numbers they stand for."""
    full = {"level": 64, "turns_ok": 250, "errors": 0, "cut": 3, "agg_tok_s": 301.5, "agg_tok_s_server": 300.2,
            "aborted": False, "settled": True,
            "ttft": {"p50": 1.2, "p90": 3.4, "p99": 9.9, "lower_bound": ["p99"]}, "decode": {"p50": 4.8, "p10": 3.9},
            "prompt": {"mean": 21000, "p100": 41000}, "reasoning_mean": 310, "reply_mean": 80,
            "tool_call_share": 0.9, "starved": 2, "preemptions_level": 0, "prefix_lost": 1, "prefix_lost_censored": 2,
            "queue_s": {"p90": 0.42},
            "metrics": {"hit_rate": 0.97, "kv_peak": 0.62, "running_mean": 57.1, "running_peak": 64,
                        "waiting_peak": 3}}
    empty = {**full, "agg_tok_s": None, "agg_tok_s_server": None,
             "ttft": {**dict.fromkeys(full["ttft"]), "lower_bound": []},
             "decode": dict.fromkeys(full["decode"]),
             "prompt": dict.fromkeys(full["prompt"]), "reasoning_mean": None, "reply_mean": None,
             "tool_call_share": None, "preemptions_level": None, "metrics": dict.fromkeys(full["metrics"]),
             "prefix_lost": None, "queue_s": {"p90": None}}
    a, b = ab.level_line(full), ab.level_line(empty)
    assert len(a.split()) == len(b.split()) == 23 and len(a) == len(b)
    assert a.split()[:6] == ["64", "250", "3", "0", "301.5", "300.2"] and b.split()[4:6] == ["-", "-"]
    assert len(a) <= len(ab.HEADER) + 2


@pytest.mark.skipif(not shutil.which("zsh"), reason="needs zsh")
@pytest.mark.parametrize("bench_exit", [0, 1])
def test_the_aegis_job_fails_after_its_shutdown_when_the_agent_bench_failed(tmp_path, bench_exit):
    """scripts/pbs_aegis_validate.sh BENCH=1 outside PBS, with stubs for aegis, the probes and agent_bench.py: a failed
    benchmark (an error, a level without turns, its timeout) fails the job, once the servers are shut down."""
    repo, aegis, calls = tmp_path / "repo", tmp_path / "aegis", tmp_path / "aegis_calls.txt"

    def script(path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)
    script(repo / "scripts" / "env.sh", "")
    script(repo / "scripts" / "probe_api.py", "print('PASS stub')\n")
    script(repo / "scripts" / "agent_bench.py", f"import sys\nsys.exit({bench_exit})\n")
    script(tmp_path / "exaforge" / "scripts" / "vllm_probe.py", "")
    script(aegis / "bin" / "python", f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    script(aegis / "bin" / "aegis", f'#!/bin/sh\necho "$1" >> {calls}\n[ "$1" = launch ] || exit 0\n'
                                    'while [ "$1" != --endpoints-file ]; do shift; done\necho 127.0.0.1:9 > "$2"\n')
    script(tmp_path / "bin" / "pkill", "#!/bin/sh\n")   # the job's sweep kills every vLLM process of $USER
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "USER": "no-such-user",
           "PBS_O_WORKDIR": str(repo), "PBS_JOBID": "1.test", "AEGIS_ENV": str(aegis), "AEGIS_CONFIG": "stub.yaml",
           "EXAFORGE": str(tmp_path / "exaforge"), "BENCH": "1",
           "EXPECT": "1"}   # the stub config has no instance count for the script's endpoint check (#19)
    r = subprocess.run(["zsh", str(SCRIPTS / "pbs_aegis_validate.sh")], env=env, capture_output=True, text=True,
                       timeout=60)
    summary = (repo / "logs" / "aegis" / "1" / "summary.txt").read_text()
    assert r.returncode == bench_exit, summary
    assert calls.read_text().split() == ["launch", "shutdown"] and f"agent_bench exit {bench_exit}" in summary
