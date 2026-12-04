"""The `toolcall` variant of scripts/pbs_serve_probe.sh (issue #20), outside PBS against stub servers, with the
helpers of tests/test_serve_probe_job.py (Aurora module environment only). End to end it runs the real probe and
its classification (vLLM and the checkpoint's tokenizer.model) against a fake Ergo that answers with real ids."""
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_serve_probe_job import REPO, Job, pytestmark  # noqa: E402,F401  (pytestmark: the same skip)

FAKE_ERGO = """\
import json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
CFG = json.load(open(sys.argv[2]))
LOCK, SERVED = threading.Lock(), [0]
class Handler(BaseHTTPRequestHandler):
    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        self.reply({"data": [{"id": "ergo", "max_model_len": 65536}]} if self.path.startswith("/v1/models") else {})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path == "/tokenize":
            return self.reply({"tokens": CFG["prompt"], "count": len(CFG["prompt"])})
        with LOCK:
            ids, finish = CFG["outputs"][SERVED[0] % len(CFG["outputs"])]
            SERVED[0] += 1
        self.reply({"choices": [{"index": 0, "text": "", "token_ids": ids, "finish_reason": finish}],
                    "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": len(ids)}})
    def log_message(self, *args):
        pass
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


@pytest.fixture
def job(tmp_path):
    job = Job(tmp_path)
    shutil.copytree(REPO / "plugin", job.repo / "plugin", ignore=shutil.ignore_patterns("__pycache__"))
    return job


def test_the_variant_fails_when_the_probe_fails(job):
    job.healthy_server()   # {} for every request: /tokenize has no tokens
    r = job.run(VARIANTS="toolcall")
    assert r.returncode == 1, r.summary
    assert "FAIL [toolcall] toolcall probe (exit 1)" in r.summary
    assert "[toolcall] no raw outputs to classify" in r.summary and "classify" not in r.summary.split("JOB FAILED")[1]


def test_the_variant_samples_and_classifies(job):
    pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
    sys.path.insert(0, str(REPO / "tests" / "chat"))
    from conftest import MODEL, ids_of, need_model_file

    need_model_file("tokenizer.model")
    from vllm_ergo_xpu.tokenizer import ErgoTokenizer

    tok = ErgoTokenizer.from_pretrained(MODEL)
    call = '{"name":"Bash","arguments":{"command":"ls"}}'
    head = '{"name":"Bash","arguments":'
    outputs = [(ids_of(tok, "ok", 2, 3, call, 4, 100), "stop"),
               (ids_of(tok, 3, head, 2, call[len(head):], 4, 100), "stop"),    # toy-027's shape
               (ids_of(tok, "The answer is 4.", 100), "stop")]
    cfg = job.tmp / "fake_ergo.json"
    cfg.write_text(json.dumps({"prompt": ids_of(tok, "User", 0, "hi", 100, "\nAssistant", 0, 1), "outputs": outputs}))
    (job.tmp / "fake_ergo.py").write_text(FAKE_ERGO)
    job.serve(f"exec python3 {job.tmp}/fake_ergo.py $PORT {cfg}")
    r = job.run(VARIANTS="toolcall", TOOLCALL_N="2", TOOLCALL_PARALLEL="2", TOOLCALL_BUDGET="60")
    assert r.returncode == 0, r.summary
    out = job.repo / "logs" / "serve" / "1" / "toolcall"
    raw = [json.loads(line) for line in (out / "toolcall_raw.jsonl").read_text().splitlines()]
    assert sum(rec["type"] == "output" for rec in raw) == 12        # 6 requests x 2
    assert "done: 12 outputs, 0 errors" in r.summary and "request errors: 0" in r.summary
    for line in ("## 12 outputs of 6 requests", "ctrl3_in_reasoning       4", "no_ctrl2                 4",
                 "call                     4", "JOB DONE"):
        assert line in r.summary, line
    assert json.loads((out / "toolcall_report.json").read_text())["outputs"][0]["results"]["stream"]
