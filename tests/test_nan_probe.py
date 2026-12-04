"""scripts/nan_probe.py. `run`: passes of the prompt set at a given concurrency against a fake vLLM that answers some
requests with vLLM's HTTP 400 for a NaN logprob; NaN failures are counted per prompt, repetition and pass, and other
failures make it exit 1. `reports`: a server log's ERGO_NAN lines, summarized and lined up with the NaN responses.
Stdlib only."""
import http.server
import importlib.util
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location("nan_probe", SCRIPTS / "nan_probe.py")
np_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(np_)
NAN_400 = b'{"error":{"message":"Out of range float values are not JSON compliant: nan","type":"BadRequestError",' \
          b'"param":null,"code":400}}'


class FakeVllm(http.server.BaseHTTPRequestHandler):
    """Greedy chat with logprobs. `server.nan` holds (prompt text, request number of that text) pairs to answer with
    the NaN 400, `server.nan_200` pairs to answer with a NaN logprob in a 200 response; `server.status` other than 200
    fails every request. Records in-flight peaks."""

    def do_POST(self):
        srv = self.server
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        text = body["messages"][-1]["content"]
        with srv.lock:
            srv.requests.append(body)
            srv.seen[text] = srv.seen.get(text, 0) + 1
            nth = srv.seen[text]
            srv.inflight += 1
            srv.peak = max(srv.peak, srv.inflight)
        time.sleep(srv.delay)
        with srv.lock:
            srv.inflight -= 1
        if srv.status != 200 or (text, nth) in srv.nan:
            msg = NAN_400 if srv.status == 200 else b'{"error": "boom"}'
            self.send_response(400 if srv.status == 200 else srv.status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(msg)))
            self.end_headers()
            return self.wfile.write(msg)
        n = body["max_tokens"]
        content = [{"token": f"token_id:{i}", "logprob": -0.1, "top_logprobs": [{"token": f"token_id:{i}",
                                                                                  "logprob": -0.1}]} for i in range(n)]
        if (text, nth) in srv.nan_200:
            content[2]["logprob"] = float("nan")   # json.dumps writes NaN, which Python's json reads back
        out = json.dumps({"choices": [{"index": 0, "message": {"content": "x"}, "logprobs": {"content": content},
                                       "token_ids": list(range(n)), "finish_reason": "length"}]}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_vllm():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    server.lock, server.requests, server.seen, server.nan, server.nan_200 = threading.Lock(), [], {}, set(), set()
    server.inflight = server.peak = 0
    server.delay, server.status = 0.05, 200
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def prompts(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps({"id": f"p{i}", "category": "test", "messages": [
        {"role": "user", "content": f"prompt {i}"}]}) + "\n" for i in range(6)))
    return path


def run(server, prompts, out, *args):
    r = subprocess.run([sys.executable, str(SCRIPTS / "nan_probe.py"), "run", f"http://127.0.0.1:{server.server_port}",
                        "--prompts", str(prompts), "--out", str(out), "--max-tokens", "4", *args],
                       capture_output=True, text=True, timeout=120)
    return r, [json.loads(line) for line in out.read_text().splitlines()]


def test_passes_parse_and_reject_nonsense():
    assert np_.parse_passes("c16x2, c1x1 c24x3") == [("c16x2", 16, 2), ("c1x1", 1, 1), ("c24x3", 24, 3)]
    for bad in ("c0x1", "c4x0", "16x2", "c4", "c4x2x"):
        with pytest.raises(ValueError):
            np_.parse_passes(bad)


def test_nan_failures_are_counted_per_prompt_repetition_and_pass(fake_vllm, prompts, tmp_path):
    fake_vllm.nan = {("prompt 3", 1), ("prompt 4", 3), ("prompt 4", 4)}   # p3 in pass 1 rep 1; p4 in pass 2 reps 1-2
    r, rows = run(fake_vllm, prompts, tmp_path / "nan.jsonl", "--passes", "c4x2,c1x2", "--label", "triton")
    assert r.returncode == 0, r.stdout + r.stderr   # NaN failures are findings, not a broken run
    meta, reqs, summary = rows[0]["meta"], rows[1:-1], rows[-1]["summary"]
    assert meta["passes"] == "c4x2,c1x2" and meta["n_prompts"] == 6 and meta["max_tokens"] == 4
    assert len(reqs) == 24 and all(x["end"] >= x["start"] for x in reqs)
    nan = sorted((x["pass"], x["rep"], x["id"]) for x in reqs if x["outcome"] == "nan")
    assert nan == [("c1x2", 1, "p4"), ("c1x2", 2, "p4"), ("c4x2", 1, "p3")]
    assert all(x["detail"] == "nan" and x["status"] == 400 for x in reqs if x["outcome"] == "nan")
    assert all(x["tokens"] == 4 for x in reqs if x["outcome"] == "ok")
    assert summary["nan"] == 3 and summary["error"] == 0 and summary["nan_by_prompt"] == {
        "p3": ["c4x2 rep 1"], "p4": ["c1x2 rep 1", "c1x2 rep 2"]}
    out = r.stdout
    assert "pass c4x2 (4 at once, 2 reps): 12 sent, 11 ok, 1 nan, 0 errors, 0 skipped; 44 tokens" in out
    assert "pass c1x2 (1 at once, 2 reps): 12 sent, 10 ok, 2 nan, 0 errors, 0 skipped; 40 tokens" in out
    assert "nan failures by prompt: p3 (c4x2 rep 1); p4 (c1x2 rep 1, c1x2 rep 2)" in out
    assert "nan probe triton: 24 requests, 3 nan in 2 prompts, 0 errors, 0 skipped" in out
    assert "[c4x2 rep 1] p3                 NaN failure (nan)" in out
    bodies = fake_vllm.requests
    assert all(b["logprobs"] is True and b["top_logprobs"] == 5 and b["temperature"] == 0 for b in bodies)
    assert len({b["cache_salt"] for b in bodies}) == 24


def test_a_nan_logprob_inside_a_200_response_counts_too(fake_vllm, prompts, tmp_path):
    fake_vllm.nan_200 = {("prompt 1", 1)}
    r, rows = run(fake_vllm, prompts, tmp_path / "nan.jsonl", "--passes", "c2x1")
    assert r.returncode == 0, r.stdout + r.stderr
    (bad,) = [x for x in rows[1:-1] if x["outcome"] != "ok"]
    assert (bad["id"], bad["outcome"], bad["status"]) == ("p1", "nan", 200)
    assert bad["detail"] == "in a 200 response: non-finite logprob at generated token 2"
    assert "nan probe: 6 requests, 1 nan in 1 prompts, 0 errors" in r.stdout


def test_a_pass_keeps_its_concurrency(fake_vllm, prompts, tmp_path):
    fake_vllm.delay = 0.3
    run(fake_vllm, prompts, tmp_path / "a.jsonl", "--passes", "c1x1")
    assert fake_vllm.peak == 1
    run(fake_vllm, prompts, tmp_path / "b.jsonl", "--passes", "c3x2")
    assert fake_vllm.peak == 3


def test_requests_past_the_deadline_are_skipped(fake_vllm, prompts, tmp_path):
    fake_vllm.delay = 0.5
    r, rows = run(fake_vllm, prompts, tmp_path / "nan.jsonl", "--passes", "c2x1,c2x1", "--deadline-s", "0.75")
    assert r.returncode == 0, r.stdout + r.stderr
    summary = rows[-1]["summary"]
    assert summary["sent"] == 4 and summary["skipped"] == 8   # two waves of 2 start before 0.75 s, the third after
    assert "pass c2x1 (2 at once, 1 reps): 0 sent, 0 ok, 0 nan, 0 errors, 6 skipped" in r.stdout


def test_other_failures_exit_1(fake_vllm, prompts, tmp_path):
    fake_vllm.status = 500
    r, rows = run(fake_vllm, prompts, tmp_path / "nan.jsonl", "--passes", "c2x1")
    assert r.returncode == 1, r.stdout + r.stderr
    assert all(x["outcome"] == "error" and x["status"] == 500 for x in rows[1:-1])
    assert "6 errors" in r.stdout and "0 nan" in r.stdout


# ---- reports -----------------------------------------------------------------------------------------------------
SERVE_LOG = """\
(APIServer pid=10) INFO 12-04 10:06:52 [api_utils.py:273] non-default args: {}
(Worker_PP0_TP0 pid=20) WARNING 12-04 10:07:01 [nan_check.py:400] ERGO_NAN checks on (pp=0 tp=0, replay on, dump off): x
(Worker_PP1_TP2 pid=21) WARNING 12-04 10:07:01 [nan_check.py:400] ERGO_NAN checks on (pp=1 tp=2, replay on, dump off): x
(Worker_PP1_TP2 pid=21) ERROR 12-04 10:20:05 [nan_check.py:300] ERGO_NAN #1 first non-finite value of forward pass 812 \
(16 tokens, positions 3..140): layer=33 site=moe.gemm2 pp=1 tp=2
(Worker_PP1_TP2 pid=21) ERROR 12-04 10:20:05 [nan_check.py:300] ERGO_NAN #1 gemm2_out (40, 8192) bfloat16: 64 non-finite
(Worker_PP2_TP0 pid=22) ERROR 12-04 10:20:05 [nan_check.py:300] ERGO_NAN #1 first non-finite value of forward pass 811 \
(16 tokens, positions 3..140): layer=43 site=pp_input pp=2 tp=0
(Worker_PP1_TP2 pid=21) ERROR 12-04 10:20:05 [nan_check.py:300] ERGO_NAN #1 NaN first appears at moe.gemm2: its inputs \
are finite
(Worker_PP1_TP2 pid=21) ERROR 12-04 10:20:05 [nan_check.py:300] ERGO_NAN #1 replay of moe.gemm2 on the same inputs: \
gemm2_out is finite, so the non-finite values did not reproduce (nondeterministic kernel)
(Worker_PP2_TP0 pid=22) ERROR 12-04 10:20:05 [nan_check.py:300] ERGO_NAN #1 came from upstream of pp_input: input x
(Worker_PP1_TP2 pid=21) WARNING 12-04 10:31:00 [nan_check.py:300] ERGO_NAN #2 repeat non-finite: layer=33 site=moe.gemm2 \
pp=1 tp=2, forward pass 990: gemm2_out 8 non-finite in 1 rows, first rows [3]
(Worker_PP0_TP0 pid=20) ERROR 12-04 10:25:00 [nan_check.py:300] ERGO_NAN #1 nondeterministic kernel output in forward pass \
5: layer=7 site=attn.core pp=0 tp=0: a rerun on the same inputs is not bit-identical
(Worker_PP0_TP0 pid=20) ERROR 12-04 10:25:00 [nan_check.py:300] ERGO_NAN #1 a third run matches the rerun (the forward \
pass used the odd one)
"""


def reports(tmp_path, log, requests=None):
    (tmp_path / "serve.log").write_text(log)
    args = [sys.executable, str(SCRIPTS / "nan_probe.py"), "reports", str(tmp_path / "serve.log")]
    if requests is not None:
        (tmp_path / "nan.jsonl").write_text("".join(json.dumps(r) + "\n" for r in requests))
        args += ["--requests", str(tmp_path / "nan.jsonl")]
    return subprocess.run(args, capture_output=True, text=True, timeout=60)


def at(hms):
    return time.mktime(time.strptime(f"2026-12-04 {hms}", "%Y-%m-%d %H:%M:%S"))


def test_reports_summarize_the_server_log_and_match_nan_responses(tmp_path):
    requests = [{"meta": {"started": "2026-12-04T10:15:00"}},
                {"pass": "c16x2", "rep": 1, "id": "code_rust", "outcome": "nan", "start": at("10:19:50"),
                 "end": at("10:20:06")},
                {"pass": "c1x1", "rep": 1, "id": "code_shell", "outcome": "nan", "start": at("10:40:00"),
                 "end": at("10:40:20")},
                {"pass": "c1x1", "rep": 1, "id": "math_dice", "outcome": "ok", "start": at("10:20:00"),
                 "end": at("10:20:10")}]
    r = reports(tmp_path, SERVE_LOG, requests)
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout.splitlines()
    assert out[0] == ("ERGO_NAN in serve.log: checks on in 2 workers; 2 first non-finite reports (+1 repeats, +0 "
                      "tallied), 1 nondeterministic kernels (+0 repeats, +0 tallied), 0 remap faults, 0 invalid routes")
    assert out[1] == ("  non-finite #1 Worker_PP1_TP2 pp=1 tp=2 at 10:20:05: layer=33 site=moe.gemm2 | NaN first "
                      "appears at moe.gemm2: its inputs are finite | replay of moe.gemm2 on the same inputs: gemm2_out "
                      "is finite, so the non-finite values did not reproduce (nondeterministic kernel)")
    assert out[2] == ("  non-finite #1 Worker_PP2_TP0 pp=2 tp=0 at 10:20:05: layer=43 site=pp_input | came from "
                      "upstream of pp_input: input x")
    assert out[3].startswith("  nondeterministic #1 Worker_PP0_TP0 pp=0 tp=0 at 10:25:00: nondeterministic kernel")
    assert out[3].endswith("| a third run matches the rerun (the forward pass used the odd one)")
    assert out[4] == "nondeterministic kernels by site: attn.core (1 layers, 1 workers)"
    assert out[5] == "non-finite sites (reports + repeats): layer=33 site=moe.gemm2 x2, layer=43 site=pp_input x1"
    assert out[6] == ("NaN responses with an ERGO_NAN non-finite report while they ran: 1 of 2; without one: code_shell "
                      "(c1x1 rep 1) -> not seen by the checks: after the logits (sampler, logprobs) or unchecked")


def test_reports_of_a_clean_log_and_of_a_missing_one(tmp_path):
    r = reports(tmp_path, SERVE_LOG.split("(Worker_PP1_TP2 pid=21) ERROR")[0])
    assert r.returncode == 0 and r.stdout.splitlines() == [
        "ERGO_NAN in serve.log: checks on in 2 workers; 0 first non-finite reports (+0 repeats, +0 tallied), 0 "
        "nondeterministic kernels (+0 repeats, +0 tallied), 0 remap faults, 0 invalid routes"], r.stdout
    r = subprocess.run([sys.executable, str(SCRIPTS / "nan_probe.py"), "reports", str(tmp_path / "missing.log")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "no server log" in r.stdout


CAPPED_LOG = """\
(Worker_PP0_TP0 pid=20) WARNING 12-04 10:07:01 [nan_check.py:400] ERGO_NAN checks on (pp=0 tp=0, replay on, dump off): x
(Worker_PP0_TP0 pid=20) ERROR 12-04 10:10:00 [nan_check.py:300] ERGO_NAN #1 nondeterministic kernel output in forward \
pass 1: layer=1 site=attn.qkv pp=0 tp=0: a rerun on the same inputs is not bit-identical
(Worker_PP0_TP0 pid=20) WARNING 12-04 10:10:01 [nan_check.py:300] ERGO_NAN #2 repeat nondeterministic: layer=1 \
site=attn.qkv pp=0 tp=0, forward pass 2: qkv differs in 1 rows, first rows [0]
(Worker_PP0_TP0 pid=20) ERROR 12-04 10:20:00 [nan_check.py:300] ERGO_NAN #3 first non-finite value of forward pass 9 \
(1 tokens, positions 5..5): layer=7 site=attn.core pp=0 tp=0
(Worker_PP0_TP0 pid=20) WARNING 12-04 10:21:00 [nan_check.py:300] ERGO_NAN #4 repeat non-finite: layer=7 \
site=attn.core pp=0 tp=0, forward pass 12: o 1 non-finite in 1 rows, first rows [0] (further non-finite repeats are \
tallied)
(Worker_PP0_TP0 pid=20) WARNING 12-04 10:31:00 [nan_check.py:300] ERGO_NAN tally non-finite: 40 more events in \
forward passes 20..60 at {t0:.3f}..{t1:.3f} (epoch s; repeat lines are capped at 200 per worker)
"""


def test_reports_after_the_repeat_cap_match_tallies_and_call_the_rest_inconclusive(tmp_path):
    """Copilot (PR #25): past the repeat cap a NaN response could be called 'not seen by the checks'. A response after
    the cap that no logged failure matches, one inside a tally's range included, is inconclusive, not unseen. Repeats
    are counted per kind (a capped nondeterministic site's repeats are not non-finite ones)."""
    log = CAPPED_LOG.format(t0=at("10:25:00"), t1=at("10:30:00"))
    requests = [{"meta": {"started": "2026-12-04T10:00:00"}},
                {"pass": "c1x1", "rep": 1, "id": "before_cap", "outcome": "nan", "start": at("10:15:00"),
                 "end": at("10:15:30")},
                {"pass": "c1x1", "rep": 1, "id": "in_tally", "outcome": "nan", "start": at("10:26:00"),
                 "end": at("10:26:30")},
                {"pass": "c1x1", "rep": 1, "id": "after_cap", "outcome": "nan", "start": at("10:40:00"),
                 "end": at("10:40:30")}]
    r = reports(tmp_path, log, requests)
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout.splitlines()
    assert out[0] == ("ERGO_NAN in serve.log: checks on in 1 workers; 1 first non-finite reports (+1 repeats, +40 "
                      "tallied), 1 nondeterministic kernels (+1 repeats, +0 tallied), 0 remap faults, 0 invalid routes")
    assert out[-1] == ("NaN responses with an ERGO_NAN non-finite report while they ran: 0 of 3; inconclusive "
                       "(non-finite repeats capped on 1 workers from 10:21:00, so a report may be unlogged): in_tally "
                       "(c1x1 rep 1), after_cap (c1x1 rep 1); without one: before_cap (c1x1 rep 1) -> not seen by the "
                       "checks: after the logits (sampler, logprobs) or unchecked")


def test_reports_match_a_tallys_first_and_last_failure_not_the_range_between(tmp_path):
    """Copilot (PR #25): a tally logs the times of its first and last failure only. With failures at 10:30:00 and
    10:30:10, a response from 10:30:04 to 10:30:06 was matched though neither ran while it did: it is inconclusive.
    One that spans the range's end is matched."""
    t0, t1 = at("10:30:00"), at("10:30:10")
    log = ("(Worker_PP0_TP0 pid=20) WARNING 12-04 10:07:01 [nan_check.py:400] ERGO_NAN checks on (pp=0 tp=0): x\n"
           "(Worker_PP0_TP0 pid=20) WARNING 12-04 10:30:10 [nan_check.py:300] ERGO_NAN tally non-finite: 2 more events "
           f"in forward passes 20..30 at {t0:.3f}..{t1:.3f} (epoch s; repeat lines are capped at 200 per worker)\n")
    requests = [{"meta": {"started": "2026-12-04T10:00:00"}},
                {"pass": "c16x2", "rep": 1, "id": "inside", "outcome": "nan", "start": at("10:30:04"),
                 "end": at("10:30:06")},
                {"pass": "c16x2", "rep": 1, "id": "at_end", "outcome": "nan", "start": at("10:30:09"),
                 "end": at("10:30:12")}]
    r = reports(tmp_path, log, requests)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.splitlines()[-1] == ("NaN responses with an ERGO_NAN non-finite report while they ran: 1 of 2; "
                                         "inconclusive (non-finite repeats capped on 1 workers from 10:30:00, so a "
                                         "report may be unlogged): inside (c16x2 rep 1)")


def test_reports_list_a_failed_report_and_a_response_during_it_is_inconclusive(tmp_path):
    """Copilot (PR #25): 'report failed' (a failure the checks saw, its report lost) was ignored, so a NaN response
    while it happened was 'not seen by the checks'. It is listed, and that response is inconclusive."""
    log = ("(Worker_PP0_TP0 pid=20) WARNING 12-04 10:07:01 [nan_check.py:400] ERGO_NAN checks on (pp=0 tp=0): x\n"
           "(Worker_PP0_TP0 pid=20) ERROR 12-04 10:20:00 [nan_check.py:300] ERGO_NAN #1 report failed at layer=3 "
           "site=attn.core pp=0 tp=0: OSError: [Errno 28] No space left on device\n")
    requests = [{"meta": {"started": "2026-12-04T10:00:00"}},
                {"pass": "c1x1", "rep": 1, "id": "during", "outcome": "nan", "start": at("10:19:50"),
                 "end": at("10:20:10")},
                {"pass": "c1x1", "rep": 1, "id": "later", "outcome": "nan", "start": at("10:30:00"),
                 "end": at("10:30:10")}]
    r = reports(tmp_path, log, requests)
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout.splitlines()
    assert out[1] == ("  Worker_PP0_TP0 at 10:20:00: report failed at layer=3 site=attn.core pp=0 tp=0: OSError: "
                      "[Errno 28] No space left on device")
    assert out[-1] == ("NaN responses with an ERGO_NAN non-finite report while they ran: 0 of 2; inconclusive (a "
                       "report failed while they ran, so its failure is unlogged): during (c1x1 rep 1); without one: "
                       "later (c1x1 rep 1) -> not seen by the checks: after the logits (sampler, logprobs) or unchecked")


def test_reports_count_a_failed_remap_validation_and_a_response_during_it_is_inconclusive(tmp_path):
    """Copilot (PR #25): 'remap validation failed' was no known kind, so the log summarized as 0 remap faults although
    that layer's permuted rows went unchecked, and a NaN response meanwhile was 'not seen by the checks'."""
    log = ("(Worker_PP0_TP1 pid=20) WARNING 12-04 10:07:01 [nan_check.py:400] ERGO_NAN checks on (pp=0 tp=1): x\n"
           "(Worker_PP0_TP1 pid=20) ERROR 12-04 10:20:00 [nan_check.py:300] ERGO_NAN #1 remap validation failed in "
           "forward pass 3: layer=5 site=moe.remap pp=0 tp=1: RuntimeError: device-side assert; this layer's permuted "
           "rows are not checked\n")
    requests = [{"meta": {"started": "2026-12-04T10:00:00"}},
                {"pass": "c1x1", "rep": 1, "id": "during", "outcome": "nan", "start": at("10:19:50"),
                 "end": at("10:20:10")}]
    r = reports(tmp_path, log, requests)
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout.splitlines()
    assert out[0].endswith(", 1 remap faults, 0 invalid routes")
    assert out[1] == ("  remap #1 Worker_PP0_TP1 pp=0 tp=1 at 10:20:00: remap validation failed in forward pass 3: "
                      "layer=5 site=moe.remap pp=0 tp=1: RuntimeError: device-side assert; this layer's permuted rows "
                      "are not checked")
    assert out[-1] == ("NaN responses with an ERGO_NAN non-finite report while they ran: 0 of 1; inconclusive (remap "
                       "validation failed while they ran, so a layer's permuted rows went unchecked): during (c1x1 "
                       "rep 1)")


def test_reports_without_a_checked_worker_call_a_nan_response_inconclusive(tmp_path):
    """Copilot (PR #25): with no 'checks on' line in the log, a NaN response was still 'not seen by the checks' and
    blamed on the sampler or unchecked code. No worker is known to have checked it: it is inconclusive."""
    log = "(APIServer pid=10) INFO 12-04 10:06:52 [api_utils.py:273] non-default args: {}\n"
    requests = [{"meta": {"started": "2026-12-04T10:00:00"}},
                {"pass": "c1x1", "rep": 1, "id": "code_rust", "outcome": "nan", "start": at("10:20:00"),
                 "end": at("10:20:10")}]
    r = reports(tmp_path, log, requests)
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout.splitlines()
    assert out[0].startswith("ERGO_NAN in serve.log: checks on in 0 workers; 0 first non-finite reports")
    assert out[-1] == ("NaN responses with an ERGO_NAN non-finite report while they ran: 0 of 1; inconclusive (no "
                       "worker logged 'checks on', so none is known to have checked): code_rust (c1x1 rep 1)")
