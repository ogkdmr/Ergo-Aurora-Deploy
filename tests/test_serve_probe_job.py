"""scripts/pbs_serve_probe.sh run outside PBS against stub servers: its exit status must say whether
the checks passed (Copilot on PR #18). Needs the Aurora module environment (the job sources
scripts/env.sh); skipped elsewhere. `sleep` is stubbed for speed and `pkill` for safety: the job's
straggler sweep would kill this user's real vLLM processes on a login node."""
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
# A healthy but useless "vLLM": 200 and {} for every request, on the port in argv[1].
STUB_SERVER = """\
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Handler(BaseHTTPRequestHandler):
    def ok(self):
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(b"{}")
    do_GET = do_POST = ok
    def log_message(self, *args):
        pass
HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Job:
    """A copy of scripts/ whose serve_ergo.sh, probe_api.py and ExaForge smoke can be replaced."""

    def __init__(self, tmp: Path):
        self.tmp, self.repo = tmp, tmp / "repo"
        shutil.copytree(REPO / "scripts", self.repo / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        (tmp / "stub_server.py").write_text(STUB_SERVER)
        self.bin = tmp / "bin"
        self.bin.mkdir()
        for name in ("sleep", "pkill"):
            self.script(self.bin / name, f'#!/bin/sh\necho {name} "$@" >> {tmp}/stub_calls\n')
        self.script(tmp / "exaforge" / "scripts" / "vllm_probe.py", "import sys\nsys.exit(0)\n")
        self.env = {k: v for k, v in os.environ.items() if k not in ("ERGO_PYTHON", "PYTHONPATH", "VLLM_PLUGINS")}
        self.env.update(PATH=f"{self.bin}:{os.environ['PATH']}", PBS_O_WORKDIR=str(self.repo), PBS_JOBID="1.test",
                        VARIANTS="installed", TESTS="0", AGENTS="0", EXAFORGE=str(tmp / "exaforge"))
        r = subprocess.run(["zsh", "-c", f"source {self.repo}/scripts/env.sh >/dev/null 2>&1; rehash; command -v pkill"],
                           capture_output=True, text=True, env=self.env, timeout=300)
        assert r.stdout.strip() == str(self.bin / "pkill"), "the job would run the real pkill"

    @staticmethod
    def script(path: Path, text: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)

    def serve(self, body: str):
        self.script(self.repo / "scripts" / "serve_ergo.sh", f"#!/bin/zsh\n{body}\n")

    def healthy_server(self):
        self.serve(f"exec python3 {self.tmp}/stub_server.py $PORT")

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


def test_job_runs_its_tests_from_the_checkout_even_with_ergo_python_set(job):
    """The pytest step must not inherit installed mode from the shell that submitted the job."""
    job.healthy_server()
    job.script(job.repo / "scripts" / "probe_api.py", "print('PASS stub')\n")
    job.script(job.repo / "tests" / "test_mode.py",
               "import os\n\n\ndef test_checkout_mode():\n    assert 'ERGO_PYTHON' not in os.environ\n")
    r = job.run(TESTS="1", ERGO_PYTHON="/nonexistent/python")
    assert r.returncode == 0, r.summary + (job.repo / "logs" / "serve" / "1" / "tests.log").read_text()
    assert "1 passed" in r.summary


def test_job_refuses_a_server_that_was_already_running(job):
    """A server outside the job's session answers /health first: the job must not probe it."""
    port = free_port()
    other = subprocess.Popen([sys.executable, str(job.tmp / "stub_server.py"), str(port)], start_new_session=True)
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.1)
        job.serve("exec /bin/sleep 300")  # our "server" stays alive but never listens
        job.script(job.repo / "scripts" / "probe_api.py", "print('PASS stub')\n")
        r = job.run(port=port)
    finally:
        other.kill()
        other.wait()
    assert r.returncode == 1, r.summary
    assert f"FAIL [installed] port {port} is served by a process outside this server's session" in r.summary
    assert "probe_api" not in r.summary


def test_job_passes_when_every_check_passes(job):
    job.healthy_server()
    job.script(job.repo / "scripts" / "probe_api.py", "print('PASS stub')\n")
    r = job.run()
    assert r.returncode == 0, r.summary
    assert "JOB DONE" in r.summary and "FAIL" not in r.summary
