"""scripts/pbs_serve_probe.sh run outside PBS against stub servers: its exit status must say whether
the checks passed (Copilot on PR #18). Needs the Aurora module environment (the job sources
scripts/env.sh); skipped elsewhere. `sleep` is stubbed for speed. `pkill` is the real one: the job may
only sweep the session of the server it started, which the foreign-server test checks."""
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
        self.env = {k: v for k, v in os.environ.items() if k not in ("ERGO_PYTHON", "PYTHONPATH", "VLLM_PLUGINS")}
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
