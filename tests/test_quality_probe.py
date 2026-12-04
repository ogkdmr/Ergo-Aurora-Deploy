"""scripts/quality_probe.py: the compare math (divergence, agreement, |dlogprob|, margins, verdict) on hand-made
rows, and `run` / `compare` end to end against a fake vLLM with deterministic logprobs. Stdlib only."""
import http.server
import importlib.util
import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location("quality_probe", SCRIPTS / "quality_probe.py")
qp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qp)
LIMITS = SimpleNamespace(tie=0.5, max_mean_dlp=0.05, noise_ratio=2.0)


def row(id_, tokens, logprobs, top=None, **kw):
    return {"id": id_, "category": "test", "tokens": tokens, "logprobs": logprobs,
            "top": top or [[[t, lp]] for t, lp in zip(tokens, logprobs)], "prompt_sha256": "h", **kw}


def test_identical_outputs_match_exactly():
    a = row("p", [1, 2, 3], [-0.1, -0.2, -0.3])
    b = row("p", [1, 2, 3], [-0.11, -0.2, -0.33])
    res, dlp = qp.compare_pair(a, b, tie=0.5)
    assert res["exact"] and res["first_divergence"] is None and res["shared"] == 3 and res["agreement"] == 1.0
    assert dlp == pytest.approx([0.01, 0.0, 0.03]) and res["max_dlp_at"] == 2
    assert res["mean_dlp"] == pytest.approx(0.04 / 3) and res["near_tie"] is None


def test_first_divergence_agreement_and_deltas_on_the_shared_prefix():
    a = row("p", [1, 2, 3, 4, 5], [-0.1, -0.2, -0.3, -0.4, -0.5],
            top=[[[1, -0.1]], [[2, -0.2]], [[3, -0.3], [9, -0.5]], [[4, -0.4]], [[5, -0.5]]])
    b = row("p", [1, 2, 9, 9], [-0.12, -0.25, -0.9, -1.0],
            top=[[[1, -0.12]], [[2, -0.25]], [[9, -0.9], [3, -1.1]], [[9, -1.0]]])
    res, dlp = qp.compare_pair(a, b, tie=0.5)
    assert (res["first_divergence"], res["shared"], res["agreement"]) == (2, 2, 0.4)   # 2 of the longer 5
    assert dlp == pytest.approx([0.02, 0.05])   # only where both saw the same context
    assert res["max_dlp"] == pytest.approx(0.05) and res["max_dlp_at"] == 1
    # at position 2, A preferred its 3 over B's 9 by 0.2, and B preferred 9 over 3 by 0.2: a 0.4 swing
    assert res["flip"] and res["swing"] == pytest.approx(0.4) and res["swing_exact"] is True
    assert res["near_tie"] is True and not res["exact"]


def test_a_flip_swings_by_both_runs_gaps():
    """A preferred its token by 0.3; B, from the same context, preferred the other one by 2.0: a 2.3 nat
    swing, wide, although A alone was near a tie."""
    a = row("p", [1, 3], [-0.1, -0.05], top=[[[1, -0.1]], [[3, -0.05], [9, -0.35]]])
    b = row("p", [1, 9], [-0.1, -0.1], top=[[[1, -0.1]], [[9, -0.1], [3, -2.1]]])
    res, _ = qp.compare_pair(a, b, tie=0.5)
    assert res["swing"] == pytest.approx(2.3) and res["swing_exact"] and res["near_tie"] is False


def test_a_token_outside_the_top_k_bounds_the_swing_from_below():
    a = row("p", [1, 3], [-0.1, -0.05], top=[[[1, -0.1]], [[3, -0.05], [7, -1.05]]])   # B's 9 is not here
    b = row("p", [1, 9], [-0.1, -0.1], top=[[[1, -0.1]], [[9, -0.1], [3, -0.2]]])
    res, _ = qp.compare_pair(a, b, tie=0.5)
    assert res["swing"] == pytest.approx(1.0 + 0.1) and res["swing_exact"] is False
    assert res["near_tie"] is False   # even the bound is wider than the tie
    a["top"][1] = [[3, -0.05], [7, -0.15]]   # a flat top-k: the bound (0.2) cannot decide
    res, _ = qp.compare_pair(a, b, tie=0.5)
    assert res["swing"] == pytest.approx(0.2) and res["near_tie"] is None


def test_an_output_that_ends_early_diverges_where_it_ends():
    res, dlp = qp.compare_pair(row("p", [1, 2, 3], [-0.1] * 3), row("p", [1, 2, 3, 4], [-0.1] * 4), tie=0.5)
    assert res["first_divergence"] == 3 and res["shared"] == 3 and res["agreement"] == 0.75 and len(dlp) == 3
    assert not res["flip"] and res["swing"] is None   # no logprob for the missing token: not a flip


def test_runs_are_paired_by_id_and_unfair_pairs_are_left_out():
    rows_a = [{"meta": {"label": "a"}}, row("ok", [1], [-0.1], prompt_sha256="s1"),
              {"id": "err", "error": "HTTPError"}, row("mism", [1], [-0.1], prompt_sha256="x"),
              row("only_a", [1], [-0.1])]
    rows_b = [row("ok", [1], [-0.3], prompt_sha256="s1"), row("err", [1], [-0.1]),
              row("mism", [1], [-0.1], prompt_sha256="y"), row("only_b", [1], [-0.1])]
    results, s, excluded = qp.compare_runs(rows_a, rows_b, tie=0.5)
    assert [r["id"] for r in results] == ["ok"] and s["prompts"] == 1 and s["mean_dlp"] == pytest.approx(0.2)
    assert excluded == {"missing": ["only_a", "only_b"], "errors": ["err"], "non_finite": [],
                        "prompt_unverified": [], "prompt_mismatch": ["mism"]}


def test_non_finite_rows_and_unhashed_prompts_are_never_compared():
    # json.loads accepts NaN: identical NaN rows once gave mean |dlogprob| nan and a CONSISTENT verdict
    nan, inf = float("nan"), float("inf")
    rows_a = [row("nan", [1], [nan]), row("top_inf", [1], [-0.1], top=[[[1, -0.1], [2, -inf]]]),
              row("no_hash", [1], [-0.1], prompt_sha256=None), row("ok", [1], [-0.1])]
    rows_b = [row("nan", [1], [nan]), row("top_inf", [1], [-0.1]), row("no_hash", [1], [-0.1]),
              row("ok", [1], [-0.1])]
    results, s, excluded = qp.compare_runs(rows_a, rows_b, tie=0.5)
    assert [r["id"] for r in results] == ["ok"]
    assert excluded["non_finite"] == ["nan", "top_inf"] and excluded["prompt_unverified"] == ["no_hash"]
    assert qp.verdict(s, None, LIMITS)[0] == "CONSISTENT" and s["prompts"] == 1   # only the sound pair counts
    rows_a, rows_b = [row("nan", [1], [nan])], [row("nan", [1], [nan])]
    _, s, _ = qp.compare_runs(rows_a, rows_b, tie=0.5)
    assert qp.verdict(s, None, LIMITS)[0] == "NO DATA"


@pytest.mark.parametrize("bad", ["chosen", "top"])
def test_parse_choice_refuses_non_finite_logprobs(bad):
    entry = {"token": "token_id:7", "logprob": float("nan") if bad == "chosen" else -0.1,
             "top_logprobs": [{"token": "token_id:7", "logprob": -0.1},
                              {"token": "token_id:8", "logprob": float("nan") if bad == "top" else -2.0}]}
    r = {"choices": [{"logprobs": {"content": [entry]}, "token_ids": [7], "message": {"content": "x"}}]}
    with pytest.raises(qp.NonFiniteError, match="generated token 0"):
        qp.parse_choice(r)


def test_summary_pools_deltas_over_tokens():
    rows_a = [row("p1", [1, 2, 3], [-0.1, -0.1, -0.1]), row("p2", [5, 6], [-1.0, -1.0])]
    rows_b = [row("p1", [1, 2, 4], [-0.2, -0.1, -0.1]), row("p2", [5, 6], [-1.0, -1.4])]
    _, s, _ = qp.compare_runs(rows_a, rows_b, tie=0.5)
    assert s["shared_tokens"] == 4 and s["mean_dlp"] == pytest.approx((0.1 + 0 + 0 + 0.4) / 4)
    assert s["max_dlp"] == pytest.approx(0.4) and s["max_dlp_where"] == ["p2", 1]
    assert (s["exact"], s["first_divergence_median"], s["flips"], s["hard_flips"]) == (1, 2, 1, 0)
    assert s["unknown_flips"] == 1   # each run's top-k holds only its own token: the swing is undecided


def summary(mean, flips=0, hard=0, prompts=10):
    return {"prompts": prompts, "mean_dlp": mean, "flips": flips, "near_tie_flips": flips - hard,
            "hard_flips": hard, "exact": prompts - flips}


@pytest.mark.parametrize("s, floor, word", [
    (summary(0.03, flips=5), None, "CONSISTENT"),
    (summary(0.08, flips=5), None, "DRIFT"),                                   # mean over the limit
    (summary(0.03, flips=5, hard=1), None, "DRIFT"),                           # a wide flip
    (summary(0.08, flips=5, hard=1), summary(0.05, flips=6, hard=1), "CONSISTENT"),   # within 2x the floor
    (summary(0.12, flips=5), summary(0.05, flips=6), "DRIFT"),                 # beyond 2x the floor
    (summary(0.03, flips=5, hard=3), summary(0.01, flips=6, hard=1), "DRIFT"),  # 3 wide flips > 2 x 1
    (summary(0.0, prompts=0), None, "NO DATA")])
def test_verdict(s, floor, word):
    assert qp.verdict(s, floor, LIMITS)[0] == word


def test_the_absolute_limit_is_a_minimum_even_with_a_quiet_floor():
    word, reason = qp.verdict(summary(0.04, flips=2), summary(0.001, flips=1), LIMITS)
    assert word == "CONSISTENT" and "0.05 minimum" in reason


class FakeVllm(http.server.BaseHTTPRequestHandler):
    """Greedy chat with logprobs, deterministic per prompt: position i holds token t = (seed + 7i) % 900 + 10,
    logprob -0.1 - 0.001 i + `server.shift`, and the runner-up t + 1 `server.gap` nats behind. From
    `server.flip_at` on, the run takes the runner-up instead, as a perturbed run would. `server.status` != 200
    fails the request; `server.no_logprobs` leaves logprobs out, `server.no_prompt_ids` the prompt token ids,
    and `server.nan_at` puts a NaN logprob at that position (json.dumps writes NaN)."""

    def reply(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply({"data": [{"id": "ergo", "max_model_len": 4096}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        srv = self.server
        srv.requests.append(body)
        if srv.status != 200:
            return self.send_error(srv.status)
        seed = len(json.dumps(body["messages"])) % 97
        tokens, content = [], []
        for i in range(srv.length):
            t = (seed + 7 * i) % 900 + 10
            chosen, other = (t + 1, t) if srv.flip_at is not None and i >= srv.flip_at else (t, t + 1)
            lp = float("nan") if i == srv.nan_at else -0.1 - 0.001 * i + srv.shift
            top = [{"token": f"token_id:{chosen}", "logprob": lp}, {"token": f"token_id:{other}", "logprob": lp - srv.gap},
                   {"token": f"token_id:{t + 500}", "logprob": lp - 5}]
            tokens.append(chosen)
            content.append({"token": f"token_id:{chosen}", "logprob": lp, "bytes": [],
                            "top_logprobs": top[:body["top_logprobs"]]})
        reply = {"id": "x", "prompt_token_ids": [seed, 1, 2, 3], "usage": {"prompt_tokens": 4},
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                              "logprobs": None if srv.no_logprobs else {"content": content},
                              "finish_reason": "length", "token_ids": tokens}]}
        if srv.no_prompt_ids:
            del reply["prompt_token_ids"]
        self.reply(reply)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_vllm():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    server.length, server.shift, server.gap, server.flip_at = 12, 0.0, 0.3, None
    server.status, server.no_logprobs, server.requests = 200, False, []
    server.no_prompt_ids, server.nan_at = False, None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def prompt_set(tmp_path):
    calc = {"type": "function", "function": {"name": "calc", "parameters": {"type": "object", "properties": {}}}}
    ps = [{"id": "plain", "category": "prose", "messages": [{"role": "user", "content": "Write a haiku."}]},
          {"id": "tools", "category": "tool", "messages": [{"role": "user", "content": "Add 2 and 3."}],
           "tools": [calc]},
          {"id": "loop", "category": "tool", "tools": [calc], "messages": [
              {"role": "user", "content": "Add 2 and 3."},
              {"role": "assistant", "content": "", "tool_calls": [
                  {"id": "c1", "type": "function", "function": {"name": "calc", "arguments": "{}"}}]},
              {"role": "tool", "tool_call_id": "c1", "content": "5"}]}]
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps(p) + "\n" for p in ps))
    return path


def run(server, prompt_set, out, *args):
    r = subprocess.run([sys.executable, str(SCRIPTS / "quality_probe.py"), "run",
                        f"http://127.0.0.1:{server.server_port}", "--prompts", str(prompt_set), "--out", str(out),
                        *args], capture_output=True, text=True, timeout=120)
    return r, [json.loads(line) for line in out.read_text().splitlines()]


def compare(*args):
    return subprocess.run([sys.executable, str(SCRIPTS / "quality_probe.py"), "compare", *map(str, args)],
                          capture_output=True, text=True, timeout=120)


def test_run_saves_tokens_logprobs_and_top_k_for_every_prompt(fake_vllm, prompt_set, tmp_path):
    r, rows = run(fake_vllm, prompt_set, tmp_path / "a.jsonl", "--label", "bf16", "--max-tokens", "12")
    assert r.returncode == 0, r.stdout + r.stderr
    meta = rows[0]["meta"]
    assert meta["label"] == "bf16" and meta["max_tokens"] == 12 and meta["max_model_len"] == 4096
    assert meta["thinking"] is False and meta["top_logprobs"] == 5 and len(meta["prompts_sha256"]) == 64
    assert [x["id"] for x in rows[1:]] == ["plain", "tools", "loop"]
    for x in rows[1:]:
        assert len(x["tokens"]) == len(x["logprobs"]) == len(x["top"]) == 12 and "error" not in x
        assert x["top"][0][0] == [x["tokens"][0], x["logprobs"][0]] and len(x["top"][0]) == 3
        assert len(x["prompt_sha256"]) == 64 and x["prompt_tokens"] == 4 and x["finish_reason"] == "length"
    assert "quality run bf16: 3/3 prompts ok, 0 errors; 36 tokens" in r.stdout
    for body in fake_vllm.requests:
        assert body["temperature"] == 0 and body["logprobs"] is True and body["top_logprobs"] == 5
        assert body["return_token_ids"] is True and body["return_tokens_as_token_ids"] is True
        assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["max_tokens"] == 12
    assert [("tools" in b) for b in fake_vllm.requests] == [False, True, True]
    assert len({b["cache_salt"] for b in fake_vllm.requests}) == 3   # a rerun cannot reuse the prefix cache


def test_run_stops_at_a_server_that_gives_no_logprobs(fake_vllm, prompt_set, tmp_path):
    fake_vllm.no_logprobs = True
    r, rows = run(fake_vllm, prompt_set, tmp_path / "a.jsonl")
    assert r.returncode == 1 and "stopping" in r.stdout, r.stdout + r.stderr
    assert len(rows) == 2 and "no logprobs" in rows[1]["error"] and len(fake_vllm.requests) == 1


def test_run_refuses_a_server_without_prompt_token_ids(fake_vllm, prompt_set, tmp_path):
    fake_vllm.no_prompt_ids = True   # nothing would show both runs saw the same prompt: stop at once
    r, rows = run(fake_vllm, prompt_set, tmp_path / "q.jsonl")
    assert r.returncode == 1 and len(rows) == 2 and "prompt_token_ids" in rows[1]["error"]


def test_run_records_nan_logprobs_as_errors_and_keeps_going(fake_vllm, prompt_set, tmp_path):
    fake_vllm.nan_at = 3   # one bad prompt does not stop the run, but none of its numbers are kept
    r, rows = run(fake_vllm, prompt_set, tmp_path / "q.jsonl")
    assert r.returncode == 1 and len(rows) == 4
    assert all("NonFiniteError" in x["error"] and "token 3" in x["error"] for x in rows[1:])
    assert all("logprobs" not in x for x in rows[1:])


def test_run_records_failed_requests_and_exits_1(fake_vllm, prompt_set, tmp_path):
    fake_vllm.status = 500
    r, rows = run(fake_vllm, prompt_set, tmp_path / "a.jsonl")
    assert r.returncode == 1, r.stdout + r.stderr
    assert [("500" in x["error"]) for x in rows[1:]] == [True, True, True]   # kept going
    assert "0/3 prompts ok, 3 errors" in r.stdout


def test_compare_end_to_end(fake_vllm, prompt_set, tmp_path):
    a, b, c, noise = (tmp_path / f"{n}.jsonl" for n in ("a", "b", "c", "noise"))
    fake_vllm.gap = 0.2                                     # runner-ups 0.2 behind: a flip swings 0.2 + 0.2
    run(fake_vllm, prompt_set, a, "--label", "bf16")
    fake_vllm.shift, fake_vllm.flip_at = 0.01, 5           # B: small deltas, near-tie flips at token 5
    run(fake_vllm, prompt_set, b, "--label", "fp8")
    fake_vllm.shift, fake_vllm.gap = 0.2, 2.0              # C: large deltas, flips that swing 2.2
    run(fake_vllm, prompt_set, c, "--label", "bad")
    fake_vllm.shift = 0.15                                  # a noisy floor: as large as C's
    run(fake_vllm, prompt_set, noise, "--label", "bf16 again")

    r = compare(a, a)
    assert r.returncode == 0 and "exact match 3/3" in r.stdout and "verdict: CONSISTENT" in r.stdout, r.stdout
    r = compare(a, b, "--json", tmp_path / "ab.json")
    assert r.returncode == 0 and "verdict: CONSISTENT" in r.stdout, r.stdout
    assert "A: bf16" in r.stdout and "B: fp8" in r.stdout and "3 near-tie flips" in r.stdout
    out = json.loads((tmp_path / "ab.json").read_text())
    assert out["verdict"] == "CONSISTENT" and out["summary"]["first_divergence_median"] == 5
    assert out["summary"]["shared_tokens"] == 15 and out["summary"]["mean_dlp"] == pytest.approx(0.01)
    assert all(p["first_divergence"] == 5 and p["near_tie"] for p in out["prompts"])
    r = compare(a, c)
    assert r.returncode == 0 and "verdict: DRIFT" in r.stdout and "3 of 3 flips swing wider" in r.stdout, r.stdout
    assert compare(a, c, "--require-pass").returncode == 1
    r = compare(a, c, "--noise", noise, "--require-pass")   # C is within 2x of a floor this noisy
    assert r.returncode == 0 and "noise floor" in r.stdout and "verdict: CONSISTENT" in r.stdout, r.stdout


def test_compare_with_nothing_comparable_exits_1(fake_vllm, prompt_set, tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    run(fake_vllm, prompt_set, a)
    fake_vllm.status = 500
    run(fake_vllm, prompt_set, b)
    r = compare(a, b)
    assert r.returncode == 1 and "verdict: NO DATA" in r.stdout and "excluded (errors): plain, tools, loop" in r.stdout
