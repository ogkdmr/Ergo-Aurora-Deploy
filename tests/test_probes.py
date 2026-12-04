"""Pass/fail logic of the endpoint probes (scripts/probe_api.py, scripts/kv_probe.py). Stdlib only."""
import http.server
import importlib.util
import io
import itertools
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe_api, kv_probe = load("probe_api"), load("kv_probe")


@pytest.mark.parametrize("text, ok", [
    ("391", True), (" 391.\n", True),
    ("391!", False), ("The answer is 391.", False), ("3910", False), ("", False), (None, False)])
def test_exact_accepts_only_the_bare_answer(text, ok):
    assert probe_api.exact(text) is ok


def test_leaked_flags_control_tokens_in_any_text():
    assert not probe_api.leaked("391", None, "")
    assert probe_api.leaked("391<ctrl100>")
    assert probe_api.leaked(None, "<eos>")
    assert probe_api.leaked("<bos>Hello")


def test_tool_call_names_and_arguments_feed_the_leak_check():
    calls = [{"id": "a", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}, {"id": "b"}]
    assert probe_api.call_texts(calls) == ["get_weather", '{"city": "Paris"}', None, None]
    assert not probe_api.leaked(*probe_api.call_texts(calls))
    calls[0]["function"]["arguments"] += "<ctrl4>"
    assert probe_api.leaked(*probe_api.call_texts(calls))


METRICS = """\
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="ergo"} 0.054
# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total{engine="0",model_name="ergo"} 3.0
vllm:num_preemptions_created{engine="0",model_name="ergo"} 1.7649e+09
vllm:num_requests_running{engine="0",model_name="ergo"} 16.0
"""


def test_metrics_reads_vllm_prometheus_text(monkeypatch):
    urls = []

    def urlopen(url, timeout):
        urls.append(url)
        return io.BytesIO(METRICS.encode())

    monkeypatch.setattr(kv_probe.urllib.request, "urlopen", urlopen)
    m = kv_probe.metrics("http://node:8000")
    assert urls == ["http://node:8000/metrics"]
    assert (m["kv"], m["preempt"], m["running"]) == (0.054, 3.0, 16.0)
    assert math.isnan(m["waiting"])  # not exported: NaN, not an error


def test_prompts_of_a_level_share_no_kv_block():
    """Each concurrent request must be a distinct context from the first token on, or prefix caching
    would make a level of k requests hold fewer than k contexts."""
    level = [kv_probe.prompt(1000, 1000 * 16 + i) for i in range(16)]  # as main() builds level 16
    assert len(level[0].split()) == 2 + 1000  # "Document <seed>:" and the words
    shared = max(len(os.path.commonprefix(pair)) for pair in itertools.combinations(level, 2))
    assert shared < 16  # characters, so fewer than one 16-token KV block


class FakeVllm(http.server.BaseHTTPRequestHandler):
    """/metrics reports `server.running` running requests; completions answer `server.status` after
    `server.delay` seconds."""

    def reply(self, body: bytes, status: int = 200):
        self.send_response(status)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply((f'vllm:kv_cache_usage_perc{{engine="0"}} 0.25\n'
                    f'vllm:num_requests_running{{engine="0"}} {self.server.running}\n'
                    'vllm:num_preemptions_total{engine="0"} 0.0\n').encode())

    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        time.sleep(self.server.delay)
        if self.server.status != 200:
            self.send_error(self.server.status)
        else:
            self.reply(json.dumps({"usage": {"prompt_tokens": 12}}).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_vllm():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    server.running, server.status, server.delay = 2, 200, 0.0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def run_kv_probe(server, tmp_path, *args):
    """kv_probe.py at level 2 against `server`: (the process, the rows it wrote)."""
    out = tmp_path / "kv.jsonl"
    r = subprocess.run([sys.executable, str(SCRIPTS / "kv_probe.py"), f"http://127.0.0.1:{server.server_port}",
                        "--len", "10", "--levels", "2", "--max-tokens", "1", "--out", str(out), *args],
                       capture_output=True, text=True, timeout=120)
    return r, [json.loads(line) for line in out.read_text().splitlines()]


def test_kv_probe_fails_after_writing_its_rows_when_requests_fail(fake_vllm, tmp_path):
    """Copilot: failed completions were only listed in a row's `errors`, and the probe exited 0."""
    fake_vllm.status = 500
    r, rows = run_kv_probe(fake_vllm, tmp_path)
    assert r.returncode == 1, r.stderr
    assert len(rows[0]["errors"]) == 2 and "500" in rows[0]["errors"][0]


def test_kv_probe_capacity_run_requires_every_context_resident(fake_vllm, tmp_path):
    fake_vllm.running, fake_vllm.delay = 1, 1.0  # the polls see one of the two contexts running
    r, rows = run_kv_probe(fake_vllm, tmp_path, "--require-resident")
    assert r.returncode == 1 and rows[0]["all_resident"] is False, r.stderr
    assert run_kv_probe(fake_vllm, tmp_path)[0].returncode == 0  # not a capacity run: no residency needed
    fake_vllm.running = 2
    r, rows = run_kv_probe(fake_vllm, tmp_path, "--require-resident")
    assert r.returncode == 0 and rows[0]["all_resident"] is True, r.stderr
