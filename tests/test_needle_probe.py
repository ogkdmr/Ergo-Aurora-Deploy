"""scripts/needle_probe.py: the grid, needle placement, grading, prompt sizing, skips and exit codes, against
a fake streaming vLLM (one token per word). Stdlib only."""
import http.server
import importlib.util
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location("needle_probe", SCRIPTS / "needle_probe.py")
needle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(needle)


def test_lengths_take_k_for_thousands_and_depths_stay_in_range():
    assert needle.parse_lengths("8k,32000, 0.5k,128K") == [8000, 32000, 500, 128000]
    assert needle.parse_depths("0, 0.5,1") == [0.0, 0.5, 1.0]
    for bad in ("0", "-8k"):
        with pytest.raises(ValueError):
            needle.parse_lengths(bad)
    with pytest.raises(ValueError):
        needle.parse_depths("0.5,1.5")


def document(messages):
    return messages[0]["content"].split("\n</document>")[0].split('">\n', 1)[1]


@pytest.mark.parametrize("depth", [0.0, 0.1, 0.5, 0.9, 1.0])
def test_the_needle_sits_at_its_depth(depth):
    h = needle.Haystack(seed=1, target=8000, depth=depth)
    messages, depth_actual = h.build(600)
    doc = document(messages)
    sentence = f"Remember this: the secret code for {h.name} is {h.code}."
    assert doc.count(h.code) == 1 and sentence in doc
    assert abs(doc.index(sentence) / (len(doc) - len(sentence)) - depth) < 0.01
    assert abs(depth_actual - depth) < 0.01
    assert messages[0]["content"].endswith(f"What is the secret code for {h.name}? Answer with only the 6-digit code.")


def test_each_request_has_its_own_document_and_needle():
    """Distinct from the first filler sentence on (and each request also gets its own cache_salt)."""
    keys = [(1, 8000, 0.1), (1, 8000, 0.5), (1, 32000, 0.1), (2, 8000, 0.1)]
    hays = [needle.Haystack(*k) for k in keys]
    docs = [document(h.build(50)[0]) for h in hays]
    assert len({d.split(". ")[0] for d in docs}) == len(keys)   # first sentences differ
    assert len({h.doc_id for h in hays}) == len(keys) and len({h.code for h in hays}) == len(keys)
    again = needle.Haystack(1, 8000, 0.1)                       # reproducible from the seed
    assert (again.name, again.code, document(again.build(50)[0])) == (hays[0].name, hays[0].code, docs[0])
    assert not re.search(r"\d", " ".join(hays[0].filler(500)))  # the needle is the document's only number


@pytest.mark.parametrize("answer, ok", [
    ("482913", True), ("The secret code for Rosa Sato is 482913.", True), ("482913\n482913", True),
    ("482913 or 123456", False), ("48291", False), ("4829130", False), ("482 913", False), ("", False), (None, False)])
def test_grade_wants_the_code_and_no_other(answer, ok):
    assert needle.grade(answer, "482913") is ok


def test_fit_returns_the_longest_prompt_within_the_target():
    calls = []

    def count(n):  # not quite linear, like a real tokenizer
        calls.append(n)
        return 130 + 13 * n + n // 7

    n, tokens = needle.fit(8000, count)
    assert tokens == count(n) <= 8000 < count(n + 1)
    assert len(calls) <= 1 + 8 + 2
    n, tokens = needle.fit(8000, lambda n: 9000 + n)   # the frame alone is too long
    assert (n, tokens) == (0, 9000)
    n, tokens = needle.fit(8000, lambda n: None)       # no /tokenize: an estimate, aimed low
    assert tokens is None and 0 < 130 + 13.1 * n < 8000


class FakeVllm(http.server.BaseHTTPRequestHandler):
    """/v1/models gives `server.max_len`; /tokenize counts one token per word, plus 10 (404 unless
    `server.tokenize`); streamed chat answers the code in the prompt, or `server.answer`, as two content
    chunks after `server.delay` s, with usage. `server.status` != 200 fails chat; `server.stream_error`
    sends an error event instead of an answer."""

    def reply(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply({"object": "list", "data": [{"id": "ergo", "object": "model", "max_model_len": self.server.max_len}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.requests.append((self.path, body))
        tokens = 10 + sum(len(m["content"].split()) for m in body["messages"])
        if self.path == "/tokenize":
            if not self.server.tokenize:
                return self.send_error(404)
            return self.reply({"count": tokens, "max_model_len": self.server.max_len, "tokens": []})
        if self.server.status != 200:
            return self.send_error(self.server.status)
        m = re.search(r"secret code for .+? is (\d{6})", body["messages"][-1]["content"])
        answer = self.server.answer if self.server.answer is not None else m.group(1)
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        time.sleep(self.server.delay)
        events = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}]
        if self.server.stream_error:
            events.append({"error": {"message": "engine died", "code": 500}})
        else:
            events += [{"choices": [{"index": 0, "delta": {"content": answer[:3]}}]},
                       {"choices": [{"index": 0, "delta": {"content": answer[3:]}, "finish_reason": "stop"}]},
                       {"choices": [], "usage": {"prompt_tokens": tokens, "completion_tokens": 2}}]
        for i, ev in enumerate(events):
            if i == 1:
                time.sleep(self.server.delay)
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_vllm():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    server.max_len, server.tokenize, server.answer, server.status = 4096, True, None, 200
    server.delay, server.stream_error, server.requests = 0.0, False, []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def run_probe(server, tmp_path, *args):
    """needle_probe.py against `server`: (the process, the JSONL rows it wrote)."""
    out = tmp_path / "needle.jsonl"
    r = subprocess.run([sys.executable, str(SCRIPTS / "needle_probe.py"), f"http://127.0.0.1:{server.server_port}",
                        "--seed", "3", "--out", str(out), *args], capture_output=True, text=True, timeout=120)
    return r, [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []


def chats(server):
    return [body for path, body in server.requests if path == "/v1/chat/completions"]


def test_probe_records_every_cell_of_the_grid(fake_vllm, tmp_path):
    r, rows = run_probe(fake_vllm, tmp_path, "--lengths", "300,600", "--depths", "0.25,0.75")
    assert r.returncode == 0, r.stdout + r.stderr
    assert [(x["target_tokens"], x["depth"]) for x in rows] == [(300, 0.25), (300, 0.75), (600, 0.25), (600, 0.75)]
    for x in rows:
        assert x["status"] == "pass" and x["pass"] is True and x["answer"] == x["code"]
        assert x["prompt_tokens"] == x["tokenized_tokens"] <= x["target_tokens"]   # real count, from usage
        assert x["target_tokens"] - x["prompt_tokens"] < 30                        # within a sentence or two
        # ms resolution: this fake can answer within 0.5 ms (latency itself: test_ttft_is_the_first_streamed_chunk)
        assert 0 <= x["ttft_s"] <= x["total_s"] and x["completion_tokens"] == 2 and x["seed"] == 3
    assert "needle: 4/4 pass, 0 fail, 0 errors, 0 skipped" in r.stdout
    bodies = chats(fake_vllm)
    assert len(bodies) == 1 + 4   # the warmup, then one request per cell
    assert all(b["stream"] and b["stream_options"] == {"include_usage": True} and b["temperature"] == 0
               and b["chat_template_kwargs"] == {"enable_thinking": False} for b in bodies)
    assert len({b["cache_salt"] for b in bodies}) == len(bodies)   # no request can hit another's prefix cache


def test_lengths_that_do_not_fit_are_skipped_with_a_note(fake_vllm, tmp_path):
    fake_vllm.max_len = 1000
    r, rows = run_probe(fake_vllm, tmp_path, "--lengths", "300,5000", "--depths", "0.5", "--no-warmup")
    assert r.returncode == 0, r.stdout + r.stderr
    assert [x["status"] for x in rows] == ["pass", "skip"]
    assert rows[1]["note"] == "target 5000 + max_tokens 32 > max_model_len 1000"
    assert "SKIP" in r.stdout and "1 skipped" in r.stdout
    assert len(chats(fake_vllm)) == 1   # nothing was sent for the skipped length


def test_nothing_fits_is_noted_and_fails_only_with_require_pass(fake_vllm, tmp_path):
    fake_vllm.max_len = 100
    r, rows = run_probe(fake_vllm, tmp_path, "--lengths", "8k", "--depths", "0.5", "--no-warmup")
    assert r.returncode == 0 and rows[0]["status"] == "skip", r.stdout + r.stderr
    assert "nothing was tested" in r.stdout
    assert run_probe(fake_vllm, tmp_path, "--lengths", "8k", "--no-warmup", "--require-pass")[0].returncode == 1


def test_a_wrong_answer_fails_its_row_but_not_the_run_unless_required(fake_vllm, tmp_path):
    fake_vllm.answer = "000000"
    r, rows = run_probe(fake_vllm, tmp_path, "--lengths", "300", "--depths", "0.5", "--no-warmup")
    assert r.returncode == 0, r.stdout + r.stderr
    assert rows[0]["status"] == "fail" and rows[0]["pass"] is False and rows[0]["answer"] == "000000"
    assert "needle: 0/1 pass, 1 fail" in r.stdout
    r, _ = run_probe(fake_vllm, tmp_path, "--lengths", "300", "--depths", "0.5", "--no-warmup", "--require-pass")
    assert r.returncode == 1


@pytest.mark.parametrize("failure", ["http500", "stream_error"])
def test_failed_requests_exit_1_after_every_row_is_written(fake_vllm, tmp_path, failure):
    if failure == "http500":
        fake_vllm.status = 500
    else:
        fake_vllm.stream_error = True
    r, rows = run_probe(fake_vllm, tmp_path, "--lengths", "300,600", "--depths", "0.5", "--no-warmup")
    assert r.returncode == 1, r.stdout + r.stderr
    assert [x["status"] for x in rows] == ["error", "error"]
    assert ("500" if failure == "http500" else "engine died") in rows[0]["error"]
    assert "2 errors" in r.stdout


def test_without_tokenize_the_prompt_is_sized_by_estimate(fake_vllm, tmp_path):
    fake_vllm.tokenize = False
    r, rows = run_probe(fake_vllm, tmp_path, "--lengths", "600", "--depths", "0.5", "--no-warmup")
    assert r.returncode == 0, r.stdout + r.stderr
    assert rows[0]["status"] == "pass" and rows[0]["tokenized_tokens"] is None and rows[0]["prompt_tokens"] > 0
    assert sum(path == "/tokenize" for path, _ in fake_vllm.requests) == 1   # asked once, then estimated


def test_ttft_is_the_first_generated_token_not_an_early_role_chunk(fake_vllm, tmp_path):
    fake_vllm.delay = 0.4   # before the first (role-only) chunk, and again before the answer
    r, rows = run_probe(fake_vllm, tmp_path, "--lengths", "300", "--depths", "0.5", "--no-warmup")
    assert r.returncode == 0, r.stdout + r.stderr
    x = rows[0]
    assert 0.35 < x["first_chunk_s"] < x["ttft_s"] <= x["total_s"] and not x["ttft_from_first_chunk"]
    assert x["ttft_s"] - x["first_chunk_s"] > 0.3   # the role chunk's head start is not counted as prefill
    assert x["prefill_tok_s"] == pytest.approx(x["prompt_tokens"] / x["ttft_s"], rel=0.01)


def test_a_bad_grid_is_a_usage_error():
    r = subprocess.run([sys.executable, str(SCRIPTS / "needle_probe.py"), "http://127.0.0.1:9", "--depths", "0.5,2"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "depths must lie in [0, 1]" in r.stderr and "Traceback" not in r.stderr


def test_an_unreachable_server_exits_1(tmp_path):
    r = subprocess.run([sys.executable, str(SCRIPTS / "needle_probe.py"), "http://127.0.0.1:9", "--lengths", "300"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "cannot read" in r.stderr
