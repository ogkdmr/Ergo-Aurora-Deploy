"""Installed mode (ERGO_PYTHON) must never fall back to the checkout's plugin.

Regression (Copilot on PR #18): with an inherited PYTHONPATH=<repo>/plugin, installed mode
only skipped *prepending* the checkout, so Python still imported it and the `installed`
probe could pass even if the selected env lacked the plugin. Needs the Aurora login
environment (the scripts `module load frameworks`); skipped elsewhere."""
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not Path("/etc/zsh.zshrc.local").exists(),
                                reason="needs the Aurora module environment")


def _zsh(script, **env):
    full = dict(os.environ, **env)
    r = subprocess.run(["zsh", "-c", script], capture_output=True, text=True, env=full,
                       cwd=REPO, timeout=300)
    return r


def test_installed_mode_drops_checkout_from_inherited_pythonpath():
    r = _zsh(f"source {REPO}/scripts/node_env.sh; print -r -- PP=$PYTHONPATH",
             PYTHONPATH=f"{REPO}/plugin:/tmp/keep-me", ERGO_PYTHON="/nonexistent/python")
    pp = [line for line in r.stdout.splitlines() if line.startswith("PP=")][-1][3:]
    assert f"{REPO}/plugin" not in pp.split(":")
    assert "/tmp/keep-me" in pp.split(":")


def test_checkout_mode_still_prepends_the_plugin():
    r = _zsh(f"source {REPO}/scripts/node_env.sh; print -r -- PP=$PYTHONPATH",
             PYTHONPATH="/tmp/keep-me")
    pp = [line for line in r.stdout.splitlines() if line.startswith("PP=")][-1][3:]
    assert pp.split(":")[0] == f"{REPO}/plugin"


def test_serve_refuses_an_env_without_the_plugin(tmp_path):
    # the frameworks python has vLLM but not this plugin installed
    fw = subprocess.run(["zsh", "-c", f"source {REPO}/scripts/env.sh >/dev/null 2>&1; rehash; command -v python"],
                        capture_output=True, text=True, timeout=300).stdout.strip()
    r = _zsh(f"{REPO}/scripts/serve_ergo.sh", ERGO_PYTHON=fw, PYTHONPATH=f"{REPO}/plugin")
    assert r.returncode != 0
    assert "cannot import vllm_ergo_xpu" in r.stderr
