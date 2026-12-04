"""scripts/pbs_serve_probe.sh run outside PBS against stub servers: its exit status must say whether
the checks passed (Copilot on PR #18). Needs the Aurora module environment (the job sources
scripts/env.sh); skipped elsewhere. `sleep` is stubbed for speed. `pkill` is the real one: the job may
only sweep the session of the server it started, which the foreign-server test checks."""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not Path("/etc/zsh.zshrc.local").exists(),
                                reason="needs the Aurora module environment")
# A healthy but useless "vLLM": 200 and {} for every request, on the port in argv[1]. GET /die makes it
# exit, as a server crash during a step would. argv[2] "metrics500" or "metricshang" breaks /metrics.
STUB_SERVER = """\
import os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
MODE = sys.argv[2] if len(sys.argv) > 2 else ""
class Handler(BaseHTTPRequestHandler):
    def ok(self):
        if self.path == "/metrics" and MODE == "metrics500":
            return self.send_error(500)
        if self.path == "/metrics" and MODE == "metricshang":
            time.sleep(30)
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(b"{}")
        if self.path == "/die":
            self.wfile.flush()
            os._exit(1)
    do_GET = do_POST = ok
    def log_message(self, *args):
        pass
HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""
# Enough of a vLLM for the real needle, quality and NaN probes, on the port in argv[1]: /v1/models (max_model_len from
# ERGO_MAX_MODEL_LEN, as serve_ergo.sh would pass it), /tokenize (a token per word), streamed chat that answers
# the needle, and greedy chat with logprobs. Given `fp8` among its args (the variant's --kv-cache-dtype fp8),
# its logprobs are 0.01 lower and it takes the runner-up from token 5 on: a near-tie flip, as FP8 KV might.
# With ERGO_NAN_CHECK=1 it logs nan_check's startup line, and answers its first request for the Rust prompt with
# vLLM's HTTP 400 for a NaN logprob, logging an ERGO_NAN report as a checked worker would.
# /v1/completions answers prompt_logprobs: every prompt token at logprob -0.1 (-0.105 given --hf-overrides, as an FP32
# head would shift it), and HTTP 400 for a NaN (as vLLM, job 9159870) for prompts starting with $FAKE_NAN_TOKEN.
FAKE_ERGO = """\
import json, os, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
FP8 = "fp8" in sys.argv[2:]
NAN = os.environ.get("ERGO_NAN_CHECK") == "1"
LOCK, NAN_SENT = threading.Lock(), []
def log(level, msg):
    print(f"(Worker_PP1_TP2 pid=77) {level} {time.strftime('%m-%d %H:%M:%S')} [nan_check.py:1] ERGO_NAN {msg}", flush=True)
if NAN:
    log("WARNING", "checks on (pp=1 tp=2, replay on, dump off): every stage of every layer is checked")
LP = -0.105 if "--hf-overrides" in sys.argv[2:] else -0.1
class Handler(BaseHTTPRequestHandler):
    def send(self, obj, ctype="application/json"):
        body = (obj if isinstance(obj, str) else json.dumps(obj)).encode()
        self.send_response(200)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path == "/v1/models":
            return self.send({"data": [{"id": "ergo", "max_model_len": int(os.environ["ERGO_MAX_MODEL_LEN"])}]})
        self.send("vllm:num_preemptions_total 0\\n", "text/plain")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path == "/v1/completions":
            ids = body["prompt"]
            if str(ids[0]) == os.environ.get("FAKE_NAN_TOKEN"):
                msg = json.dumps({"error": {"message": "Out of range float values are not JSON compliant: nan",
                                            "code": 400}}).encode()
                self.send_response(400)
                self.send_header("content-length", str(len(msg)))
                self.end_headers()
                return self.wfile.write(msg)
            plp = [None] + [{str(t): {"logprob": LP, "rank": 1, "decoded_token": "x"},
                             str(t + 1): {"logprob": LP - 1, "rank": 2, "decoded_token": "y"}} for t in ids[1:]]
            return self.send({"choices": [{"index": 0, "text": "", "prompt_logprobs": plp}]})
        text = " ".join(m.get("content") or "" for m in body["messages"])
        n = 10 + len(text.split())
        if self.path == "/tokenize":
            return self.send({"count": n, "tokens": [], "max_model_len": 0})
        if body.get("stream"):
            code = (re.findall(r"is (\\d{6})\\.", text) or ["000000"])[0]
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            for ev in ({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
                       {"choices": [{"index": 0, "delta": {"content": code}, "finish_reason": "stop"}]},
                       {"choices": [], "usage": {"prompt_tokens": n, "completion_tokens": 1}}):
                self.wfile.write(f"data: {json.dumps(ev)}\\n\\n".encode())
            return self.wfile.write(b"data: [DONE]\\n\\n")
        with LOCK:
            nan = NAN and "Rust function" in text and not NAN_SENT
            NAN_SENT.append(1) if nan else None
        if nan:
            log("ERROR", "#1 first non-finite value of forward pass 3 (1 tokens, positions 9..9): layer=33 "
                "site=moe.gemm2 pp=1 tp=2")
            log("ERROR", "#1 NaN first appears at moe.gemm2: its inputs are finite")
            msg = b'{"error":{"message":"Out of range float values are not JSON compliant: nan","code":400}}'
            self.send_response(400)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(msg)))
            self.end_headers()
            return self.wfile.write(msg)
        seed, content, ids = len(text) % 97, [], []
        for i in range(body["max_tokens"]):
            t = (seed + 7 * i) % 900 + 10
            chosen, other = (t + 1, t) if FP8 and i >= 5 else (t, t + 1)
            lp = -0.11 if FP8 else -0.1
            content.append({"token": f"token_id:{chosen}", "logprob": lp, "top_logprobs": [
                {"token": f"token_id:{chosen}", "logprob": lp}, {"token": f"token_id:{other}", "logprob": lp - 0.2}]})
            ids.append(chosen)
        self.send({"prompt_token_ids": [seed], "usage": {"prompt_tokens": n}, "choices": [{"index": 0,
                   "message": {"content": "x"}, "logprobs": {"content": content}, "token_ids": ids,
                   "finish_reason": "length"}]})
    def log_message(self, *args):
        pass
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""
# hf_reference_logits.py's reference step as the job runs it (`$HFREF_PYTHON scripts/hf_reference_logits.py ... --out
# X`): writes a reference for two prompts at logprob -0.11 per token, and records its tile mask and whether a server
# had started (the fake server's start log) to $FAKE_HFREF_SEEN.
FAKE_HFREF = """\
import json, os, sys
out = sys.argv[sys.argv.index("--out") + 1]
with open(os.environ["FAKE_HFREF_SEEN"], "w") as f:
    json.dump({"argv": sys.argv[1:], "mask": os.environ.get("ZE_AFFINITY_MASK"),
               "server_started": os.path.exists(os.environ["FAKE_STARTS"])}, f)
if os.environ.get("FAKE_HFREF_FAIL"):
    sys.exit(1)
prompts = []
for ids in ([7, 11, 13, 17, 19], [23, 29, 31]):
    pos = [{"next": t, "next_logprob": -0.11, "top": [[t, -0.11], [t + 1, -1.11]]} for t in ids[1:]]
    prompts.append({"text": f"prompt {ids[0]}", "token_ids": ids, "reference": pos})
with open(out, "w") as f:
    json.dump({"meta": {"top_k": 2}, "prompts": prompts}, f)
print("wrote", out)
"""
# A server's worker that left its process group but not its session (argv[1]: where to write its pid).
STRAGGLER = """\
import os, sys, time
os.setpgid(0, 0)
with open(sys.argv[1], "w") as f:
    f.write(str(os.getpid()))
time.sleep(300)
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_listening(port: int):
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"nothing listens on {port}")


def gone(pid: int) -> bool:
    """The process has exited (and been reaped), within a few seconds."""
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


class Job:
    """A copy of scripts/ whose serve_ergo.sh, probe_api.py and ExaForge smoke can be replaced."""

    def __init__(self, tmp: Path):
        self.tmp, self.repo = tmp, tmp / "repo"
        shutil.copytree(REPO / "scripts", self.repo / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        (tmp / "stub_server.py").write_text(STUB_SERVER)
        (tmp / "straggler.py").write_text(STRAGGLER)
        self.bin = tmp / "bin"
        self.bin.mkdir()
        self.script(self.bin / "sleep", "#!/bin/sh\n")
        self.script(tmp / "exaforge" / "scripts" / "vllm_probe.py", "import sys\nsys.exit(0)\n")
        self.env = {k: v for k, v in os.environ.items()
                    if k not in ("ERGO_PYTHON", "PYTHONPATH", "VLLM_PLUGINS", "ERGO_MAX_MODEL_LEN", "ERGO_TRITON")}
        self.env.update(PATH=f"{self.bin}:{os.environ['PATH']}", PBS_O_WORKDIR=str(self.repo), PBS_JOBID="1.test",
                        VARIANTS="installed", TESTS="0", AGENTS="0", EXAFORGE=str(tmp / "exaforge"))

    @staticmethod
    def script(path: Path, text: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)

    def serve(self, body: str):
        self.script(self.repo / "scripts" / "serve_ergo.sh", f"#!/bin/zsh\n{body}\n")

    def healthy_server(self, mode=""):
        self.serve(f"exec python3 {self.tmp}/stub_server.py $PORT {mode}")

    def fake_ergo(self):
        """Serve FAKE_ERGO, and log each start's arguments and server-side env to `self.starts`."""
        self.starts = self.tmp / "starts.txt"
        (self.tmp / "fake_ergo.py").write_text(FAKE_ERGO)
        self.serve(f'echo "args=[$*] len=${{ERGO_MAX_MODEL_LEN-unset}} triton=${{ERGO_TRITON-unset}}'
                   f' nan=${{ERGO_NAN_CHECK-unset}}" >> {self.starts}\n'
                   f'export ERGO_MAX_MODEL_LEN=${{ERGO_MAX_MODEL_LEN:-65536}}\n'
                   f'exec python3 {self.tmp}/fake_ergo.py $PORT "$@"')

    def run(self, port=None, **env):
        r = subprocess.run(["zsh", str(self.repo / "scripts" / "pbs_serve_probe.sh")], capture_output=True,
                           text=True, env={**self.env, "PORT": str(port or free_port()), **env}, timeout=300)
        r.summary = (self.repo / "logs" / "serve" / "1" / "summary.txt").read_text()
        return r


@pytest.fixture
def job(tmp_path):
    return Job(tmp_path)


def test_job_fails_when_the_server_dies(job):
    job.serve("exit 1")
    r = job.run()
    assert r.returncode == 1, r.summary
    assert "FAIL [installed] SERVER DIED" in r.summary and "JOB FAILED" in r.summary


def test_job_fails_when_a_probe_fails_and_counts_every_variant(job):
    job.healthy_server()  # the real probe_api.py gets {} and fails
    r = job.run(VARIANTS="installed bogus")
    assert r.returncode == 1, r.summary
    assert "FAIL [installed] probe_api (exit 1)" in r.summary
    assert "FAIL unknown variant bogus" in r.summary
    assert "ExaForge smoke" not in r.summary.split("JOB FAILED")[1]  # the stub smoke passed


def test_job_fails_when_the_tests_fail(job):
    job.healthy_server()
    job.script(job.repo / "scripts" / "probe_api.py", "print('PASS stub')\n")
    r = job.run(TESTS="1")  # the copy has no tests/: pytest exits 4
    assert r.returncode == 1, r.summary
    assert "FAIL pytest" in r.summary


def killer(url_arg: int, only_if: str = "True") -> str:
    """A stub probe that crashes the stub server (GET /die); its base URL is sys.argv[url_arg]."""
    return (f"import sys, urllib.request\nif {only_if}:\n    try:\n"
            f"        urllib.request.urlopen(sys.argv[{url_arg}] + '/die', timeout=5)\n"
            "    except Exception:\n        pass\n")


def test_job_fails_when_the_server_dies_during_the_kv_probe(job):
    """Copilot: a crash during a later step left FAILED empty, so the job still exited 0."""
    job.healthy_server()
    job.script(job.repo / "scripts" / "probe_api.py", "print('PASS stub')\n")
    job.script(job.repo / "scripts" / "kv_probe.py", killer(1))
    r = job.run(VARIANTS="eager")  # steps: probe kv
    assert r.returncode == 1, r.summary
    assert "FAIL [eager] SERVER DIED during kv_probe" in r.summary


def test_job_fails_when_the_server_dies_during_the_bench(job):
    job.healthy_server()
    job.script(job.repo / "scripts" / "probe_api.py", "print('PASS stub')\n")
    job.script(job.tmp / "exaforge" / "scripts" / "vllm_probe.py", killer(2, only_if="sys.argv[1] == 'bench'"))
    r = job.run(VARIANTS="graphs")  # steps: probe bench kv
    assert r.returncode == 1, r.summary
    assert "FAIL [graphs] SERVER DIED during ExaForge bench" in r.summary
    assert "kv_probe" not in r.summary  # the variant stops at the dead server


def test_job_fails_when_a_kv_probe_exits_non_zero(job):
    job.healthy_server()
    job.script(job.repo / "scripts" / "kv_probe.py", "import sys\nsys.exit(3)\n")
    r = job.run(VARIANTS="eager_cap")  # steps: kvcap
    assert r.returncode == 1, r.summary
    assert "FAIL [eager_cap] kv_probe capacity (exit 3)" in r.summary


@pytest.mark.parametrize("mode, curl_exit", [("metrics500", 22), ("metricshang", 28)])
def test_job_fails_when_the_final_metrics_request_fails(job, mode, curl_exit):
    """Copilot: the last /metrics request had no timeout and its failure was ignored, so a server that
    broke after the last step still gave JOB DONE. Now -m 10, and a failure fails the variant."""
    job.healthy_server(mode)
    job.script(job.repo / "scripts" / "probe_api.py", "print('PASS stub')\n")
    r = job.run()
    assert r.returncode == 1, r.summary
    assert f"FAIL [installed] /metrics (curl exit {curl_exit})" in r.summary


def test_job_runs_its_tests_from_the_checkout_even_with_ergo_python_set(job):
    """The pytest step must not inherit installed mode from the shell that submitted the job."""
    job.healthy_server()
    job.script(job.repo / "scripts" / "probe_api.py", "print('PASS stub')\n")
    job.script(job.repo / "tests" / "test_mode.py",
               "import os\n\n\ndef test_checkout_mode():\n    assert 'ERGO_PYTHON' not in os.environ\n")
    r = job.run(TESTS="1", ERGO_PYTHON="/nonexistent/python")
    assert r.returncode == 0, r.summary + (job.repo / "logs" / "serve" / "1" / "tests.log").read_text()
    assert "1 passed" in r.summary


def test_job_refuses_a_foreign_server_and_leaves_it_running(job):
    """A server outside the job's session answers /health first: the job must not probe it, nor kill it.
    It is a real same-user process whose command line matches the old user-wide straggler sweep,
    `pkill -u $USER -f 'vllm serve|...'`, which killed it (Copilot P1)."""
    port = free_port()
    other = subprocess.Popen([sys.executable, str(job.tmp / "stub_server.py"), str(port), "vllm", "serve"],
                             start_new_session=True)
    try:
        wait_listening(port)
        job.serve("exec /bin/sleep 300")  # our "server" stays alive but never listens
        job.script(job.repo / "scripts" / "probe_api.py", "print('PASS stub')\n")
        r = job.run(port=port)
        survived = other.poll() is None
    finally:
        other.kill()
        other.wait()
    assert r.returncode == 1, r.summary
    assert f"FAIL [installed] port {port} is served by a process outside this server's session" in r.summary
    assert "probe_api" not in r.summary
    assert survived, "the job killed a server it did not start"


def test_stop_server_sweeps_stragglers_of_its_own_session(job):
    """A worker that left the server's process group, but not its session, is still killed."""
    pidfile = job.tmp / "straggler.pid"
    job.serve(f"python3 {job.tmp}/straggler.py {pidfile} &\nexec python3 {job.tmp}/stub_server.py $PORT")
    job.script(job.repo / "scripts" / "probe_api.py", "print('PASS stub')\n")
    r = job.run()
    assert r.returncode == 0, r.summary
    assert gone(int(pidfile.read_text())), "a straggler of the server's session survived"


def test_job_passes_when_every_check_passes(job):
    job.healthy_server()
    job.script(job.repo / "scripts" / "probe_api.py", "print('PASS stub')\n")
    r = job.run()
    assert r.returncode == 0, r.summary
    assert "JOB DONE" in r.summary and "FAIL" not in r.summary


QUICK = {"NEEDLE_LENGTHS": "1k,2k", "NEEDLE_DEPTHS": "0.5", "PREFILL_LENS": "500", "QUALITY_MAX_TOKENS": "8"}


def test_quality_serves_bf16_then_fp8_kv_and_compares_them(job):
    """VARIANTS=quality, with the real probes: a BF16-KV server, then an FP8-KV one, both at 131072 tokens. Each
    runs the prefill rows, the quality run (BF16 twice: the noise floor) and the needle grid; FP8 is compared
    with BF16, against that floor."""
    job.fake_ergo()
    r = job.run(VARIANTS="quality", **QUICK)
    assert r.returncode == 0, r.summary
    assert job.starts.read_text().splitlines() == ["args=[] len=131072 triton=unset nan=unset",
                                                   "args=[--kv-cache-dtype fp8] len=131072 triton=unset nan=unset"]
    out = job.repo / "logs" / "serve" / "1"
    for v in ("quality_bf16", "quality_fp8"):
        assert all((out / v / f).stat().st_size for f in ("prefill.jsonl", "needle.jsonl", "quality.jsonl"))
    noise = (out / "quality_bf16" / "quality_noise.txt").read_text()
    assert "exact match 24/24" in noise and "verdict: CONSISTENT" in noise   # the fake is deterministic
    compare = (out / "quality_fp8" / "quality_compare.txt").read_text()
    assert "noise floor (A vs" in compare and "24 near-tie flips" in compare and "verdict: CONSISTENT" in compare
    assert json.loads((out / "quality_fp8" / "quality_compare.json").read_text())["summary"]["prompts"] == 24
    s = r.summary
    assert s.count("needle: 1/1 pass") == 2 and s.count("needle: 2/2 pass") == 2   # prefill row; the grid
    assert "quality run quality_bf16: 24/24 prompts ok" in s and "quality run quality_bf16_rerun: 24/24" in s
    assert "quality run quality_fp8: 24/24 prompts ok" in s and s.count("verdict: CONSISTENT") == 2
    assert s.index("[quality_bf16] quality run quality ") < s.index("[quality_bf16] needle grid")
    assert "JOB DONE" in s and "FAIL" not in s


def test_quality_server_settings_stay_with_their_variant(job):
    """The torch path and the 131072-token default go to the quality variant's server only; a length the
    job sets wins. With no baseline in the job or QUALITY_BASE, the comparison is skipped with a note."""
    job.fake_ergo()
    job.script(job.repo / "scripts" / "probe_api.py", "print('PASS stub')\n")
    job.script(job.repo / "scripts" / "kv_probe.py", "import sys\nsys.exit(0)\n")
    r = job.run(VARIANTS="quality_torch eager", **QUICK)
    assert r.returncode == 0, r.summary
    assert "[quality_torch] no quality baseline to compare with" in r.summary
    assert job.starts.read_text().splitlines() == ["args=[] len=131072 triton=0 nan=unset",
                                                   "args=[] len=unset triton=unset nan=unset"]
    job.starts.unlink()
    r = job.run(VARIANTS="quality_torch eager", ERGO_MAX_MODEL_LEN="65536", **QUICK)
    assert r.returncode == 0, r.summary
    assert job.starts.read_text().splitlines() == ["args=[] len=65536 triton=0 nan=unset",
                                                   "args=[] len=65536 triton=unset nan=unset"]


def test_job_fails_when_a_quality_run_fails(job):
    job.fake_ergo()
    job.script(job.repo / "scripts" / "quality_probe.py", "import sys\nsys.exit(1 if sys.argv[1] == 'run' else 0)\n")
    r = job.run(VARIANTS="quality_bf16", **QUICK)
    assert r.returncode == 1, r.summary
    assert "FAIL [quality_bf16] quality run quality (exit 1)" in r.summary
    assert "needle: 2/2 pass" in r.summary   # the server is fine: the variant goes on


def test_job_fails_when_a_quality_comparison_has_nothing_to_compare(job, tmp_path):
    """QUALITY_BASE names a run whose every request failed: compare finds no prompt to compare and exits 1."""
    base = tmp_path / "base.jsonl"
    base.write_text(json.dumps({"meta": {"label": "broken"}}) + "\n" + json.dumps({"id": "code_sql", "error": "x"}))
    job.fake_ergo()
    r = job.run(VARIANTS="quality_fp8", QUALITY_BASE=str(base), **QUICK)
    assert r.returncode == 1, r.summary
    assert "verdict: NO DATA" in r.summary and "FAIL [quality_fp8] quality compare quality_compare.txt (exit 1)" in r.summary


AGENT_QUICK = {"AGENT_LEVELS": "1 2", "AGENT_BUDGET": "3",   # spaces: qsub -v cannot pass commas
               "AGENT_ARGS": "--warmup 0 --grace 1 --gap 0-0.05 --turns 2 --settle 1 --metrics-interval 0.2"}


def test_agent_bench_serves_bf16_then_fp8_kv_and_runs_the_sessions(job):
    """VARIANTS="agent_bench agent_bench_fp8", with the real agent_bench.py against the fake Ergo: each server
    starts at 131072 tokens with the per-request details on, FP8 adds --kv-cache-dtype fp8, and every level's row
    reaches the summary."""
    job.fake_ergo()
    r = job.run(VARIANTS="agent_bench agent_bench_fp8", **AGENT_QUICK)
    assert r.returncode == 0, r.summary
    details = "--enable-prompt-tokens-details --enable-per-request-metrics"
    assert job.starts.read_text().splitlines() == [f"args=[{details}] len=131072 triton=unset nan=unset",
                                                   f"args=[--kv-cache-dtype fp8 {details}] len=131072 triton=unset nan=unset"]
    out = job.repo / "logs" / "serve" / "1"
    for v in ("agent_bench", "agent_bench_fp8"):
        rows = [json.loads(line) for line in (out / v / "agent_bench.jsonl").read_text().splitlines()]
        assert rows[0]["kind"] == "meta" and rows[0]["seed"] == 1 and rows[0]["levels"] == [1, 2]
        assert [x["level"] for x in rows if x["kind"] == "level"] == [1, 2]
        assert all(x["status"] == "ok" for x in rows if x["kind"] == "turn")
    s = r.summary
    assert s.count("agent_bench (sessions 1,2, 3 s per level, --warmup 0") == 2
    assert s.count("sessions  turns  cut") == 2 and s.count("sessions  context") == 2
    assert s.count("agent_bench: 2/2 levels") == 2 and "JOB DONE" in s and "FAIL" not in s


def test_job_fails_when_the_agent_bench_fails(job):
    job.fake_ergo()
    job.script(job.repo / "scripts" / "agent_bench.py", "import sys\nprint('agent_bench: 0/1 levels')\nsys.exit(1)\n")
    r = job.run(VARIANTS="agent_bench", **AGENT_QUICK)
    assert r.returncode == 1, r.summary
    assert "FAIL [agent_bench] agent_bench (exit 1)" in r.summary and "agent_bench: 0/1 levels" in r.summary
NANHUNT = {"NANHUNT_PASSES": "c4x1,c1x1", "NANHUNT_MAX_TOKENS": "8"}


def test_nanhunt_serves_triton_then_torch_with_the_checks_on_and_counts_nan_responses(job):
    """VARIANTS=nanhunt with the real NaN probe: a server with ERGO_NAN_CHECK=1 and the Triton kernels, then one on
    the torch path, the NaN switches on neither later variant. Each server's Rust prompt fails once with the NaN 400
    while the fake logs an ERGO_NAN report: counted in the probe's summary and matched in nanhunt.txt."""
    job.fake_ergo()
    job.script(job.repo / "scripts" / "probe_api.py", "print('PASS stub')\n")
    job.script(job.repo / "scripts" / "kv_probe.py", "import sys\nsys.exit(0)\n")
    r = job.run(VARIANTS="nanhunt eager", **NANHUNT)
    assert r.returncode == 0, r.summary   # NaN responses are findings, not a failed job
    assert job.starts.read_text().splitlines() == ["args=[] len=131072 triton=1 nan=1",
                                                   "args=[] len=131072 triton=0 nan=1",
                                                   "args=[] len=unset triton=unset nan=unset"]
    s, out = r.summary, job.repo / "logs" / "serve" / "1"
    for v in ("nanhunt_triton", "nanhunt_torch"):
        assert f"[{v}] nan probe (passes c4x1,c1x1, 8 tokens, no new request after 780 s)" in s
        assert f"nan probe {v}: 48 requests, 1 nan in 1 prompts, 0 errors, 0 skipped" in s
        assert "nan failures by prompt: code_rust (c4x1 rep 1)" in s
        report = (out / v / "nanhunt.txt").read_text()
        assert "checks on in 1 workers; 1 first non-finite reports (+0 repeats, +0 tallied)" in report
        assert "layer=33 site=moe.gemm2 | NaN first appears at moe.gemm2: its inputs are finite" in report
        assert "NaN responses with an ERGO_NAN non-finite report while they ran: 1 of 1" in report
        assert (out / v / "ergo_nan.log").read_text().count("ERGO_NAN") == 3
        assert len((out / v / "nan.jsonl").read_text().splitlines()) == 50   # meta, 48 requests, summary
    assert s.index("[nanhunt_torch] nan probe") < s.index("[eager] probe_api")
    assert "JOB DONE" in s and "FAIL" not in s


def test_nanhunt_triton_turns_triton_on_whatever_the_submitting_shell_set(job):
    """Copilot (PR #25): nanhunt_triton inherited ERGO_TRITON=0 from the submitting shell, and then both variants ran
    the torch path. It sets ERGO_TRITON=1 itself."""
    job.fake_ergo()
    r = job.run(VARIANTS="nanhunt_triton", ERGO_TRITON="0", **NANHUNT)
    assert r.returncode == 0, r.summary
    assert job.starts.read_text().splitlines() == ["args=[] len=131072 triton=1 nan=1"]


def test_job_fails_when_the_nan_reports_fail(job):
    """Copilot (PR #25): only the request probe's exit counted, so a job whose `nan_probe.py reports` crashed passed,
    with a traceback for its summary. That step's failure fails the job."""
    job.fake_ergo()
    job.script(job.repo / "scripts" / "nan_probe.py",
               "import sys\nif sys.argv[1] == 'reports':\n    raise RuntimeError('a broken parser')\n")
    r = job.run(VARIANTS="nanhunt_triton", **NANHUNT)
    assert r.returncode == 1, r.summary
    assert "FAIL [nanhunt_triton] nan_probe.py reports (exit 1, see nanhunt_triton/nanhunt.txt)" in r.summary


def test_nanhunt_probe_time_fits_the_job_budget(job):
    """The first of two servers gets half of what the budget leaves after the second one's start; the last gets the
    rest, both capped at NANHUNT_DEADLINE."""
    job.fake_ergo()
    r = job.run(VARIANTS="nanhunt", NANHUNT_BUDGET="2000", NANHUNT_DEADLINE="5000", **NANHUNT)
    assert r.returncode == 0, r.summary
    first = int(r.summary.split("[nanhunt_triton] nan probe")[1].split("no new request after ")[1].split(" s)")[0])
    last = int(r.summary.split("[nanhunt_torch] nan probe")[1].split("no new request after ")[1].split(" s)")[0])
    assert 515 <= first <= 520 and 1780 <= last <= 1790   # (2000 - t - 420 - 540) / 2 and 2000 - t - 210, t ~ 0-10 s
    r = job.run(VARIANTS="nanhunt", NANHUNT_BUDGET="900", NANHUNT_DEADLINE="300", **NANHUNT)
    assert "[nanhunt_triton] nan probe (passes c4x1,c1x1, 8 tokens, no new request after 60 s)" in r.summary
    assert "[nanhunt_torch] nan probe (passes c4x1,c1x1, 8 tokens, no new request after 300 s)" in r.summary
def hfref_job(job):
    """The fake server, and FAKE_HFREF as the reference step: HFREF_PYTHON is a wrapper that drops the script path
    (the job's `$HFREF_PYTHON scripts/hf_reference_logits.py ...`) and runs FAKE_HFREF; the comparison step still
    runs the real script."""
    job.fake_ergo()
    job.script(job.tmp / "fake_hfref.py", FAKE_HFREF)
    job.script(job.tmp / "hfref_python", f"#!/bin/sh\nshift\nexec python3 {job.tmp}/fake_hfref.py \"$@\"\n")
    job.seen = job.tmp / "hfref_seen.json"
    return {"HFREF_PYTHON": str(job.tmp / "hfref_python"), "FAKE_HFREF_SEEN": str(job.seen),
            "FAKE_STARTS": str(job.starts)}


def test_hfref_runs_the_reference_first_then_compares_each_server(job):
    """VARIANTS=hfref: the transformers reference once, on tile 0 and before any server; then a BF16-logits server and
    an FP32-logits one (--hf-overrides head_dtype float32), each compared with the reference, per prompt and overall."""
    env = hfref_job(job)
    r = job.run(VARIANTS="hfref", **env)
    assert r.returncode == 0, r.summary
    seen = json.loads(job.seen.read_text())
    assert seen["mask"] == "0" and seen["server_started"] is False
    assert seen["argv"][-2:] == ["--out", str(job.repo / "logs" / "serve" / "1" / "hfref" / "hf_ref.json")]
    assert job.starts.read_text().splitlines() == ["args=[] len=unset triton=unset nan=unset",
                                                   'args=[--hf-overrides {"head_dtype":"float32"}] len=unset triton=unset nan=unset']
    s = r.summary
    assert s.index("hfref: transformers reference on tile 0") < s.index("[hfref_bf16] vllm serve")
    out = job.repo / "logs" / "serve" / "1"
    for v, delta in (("hfref_bf16", 0.01), ("hfref_fp32head", 0.005)):
        data = json.loads((out / v / "hf_vs_vllm.json").read_text())
        assert data["overall"]["positions"] == 6 and data["overall"]["top1_agree"] == 1.0
        assert abs(data["overall"]["next_mean"] - delta) < 1e-9 and abs(data["overall"]["next_max"] - delta) < 1e-9
        rows = [line for line in s.splitlines() if line.startswith(f"[{v}] ")]
        assert any(line.startswith(f"[{v}] prompt 7 ") and "100.0%" in line for line in rows), rows
        assert any(line.startswith(f"[{v}] ALL ") and f"{delta:.4f}" in line for line in rows), rows
    assert "JOB DONE" in s and "FAIL" not in s


def test_hfref_skips_its_servers_when_the_reference_fails(job):
    env = hfref_job(job)
    r = job.run(VARIANTS="hfref", FAKE_HFREF_FAIL="1", **env)
    assert r.returncode == 1, r.summary
    assert "FAIL hfref reference (exit 1, see hfref/hf_ref.log)" in r.summary
    assert "[hfref_bf16] skipped: no transformers reference" in r.summary
    assert "[hfref_fp32head] skipped: no transformers reference" in r.summary
    assert not job.starts.exists(), "a server started without a reference"


def test_hfref_reuses_an_earlier_reference_and_reports_a_failed_request(job, tmp_path):
    """HFREF_REFERENCE skips the reference step. A request the server answers with HTTP 400 (a NaN) fails the
    comparison step, with the prompt's row saying why; the other prompt is still compared."""
    env = hfref_job(job)
    ref = tmp_path / "earlier_hf_ref.json"
    subprocess.run(["python3", str(job.tmp / "fake_hfref.py"), "--out", str(ref)], check=True,
                   env={**os.environ, "FAKE_HFREF_SEEN": str(tmp_path / "unused.json"), "FAKE_STARTS": "/nonexistent"})
    r = job.run(VARIANTS="hfref_bf16", HFREF_REFERENCE=str(ref), FAKE_NAN_TOKEN="23", **env)
    assert r.returncode == 1, r.summary
    assert not job.seen.exists(), "the reference step ran despite HFREF_REFERENCE"
    assert f"hfref: the transformers reference is {ref} (HFREF_REFERENCE)" in r.summary
    assert "[hfref_bf16] prompt 23" in r.summary and "ERROR HTTP 400: Out of range float values" in r.summary
    assert "1 of 2 requests failed" in r.summary and "FAIL [hfref_bf16] hfref comparison (exit 1)" in r.summary


def test_hfref_fails_on_a_missing_reference_file(job, tmp_path):
    env = hfref_job(job)
    r = job.run(VARIANTS="hfref_fp32head", HFREF_REFERENCE=str(tmp_path / "none.json"), **env)
    assert r.returncode == 1, r.summary
    assert "is missing or empty" in r.summary and "[hfref_fp32head] skipped" in r.summary
    assert not job.starts.exists()
