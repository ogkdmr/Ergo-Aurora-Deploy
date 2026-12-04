"""Installed mode (ERGO_PYTHON) must never fall back to the checkout's plugin.

Regression (Copilot on PR #18): with an inherited PYTHONPATH=<repo>/plugin, installed mode
only skipped *prepending* the checkout, so Python still imported it and the `installed`
probe could pass even if the selected env lacked the plugin. Needs the Aurora login
environment (the scripts `module load frameworks`); skipped elsewhere. The plugin-related
variables are set explicitly in every test, never inherited from the caller."""
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not Path("/etc/zsh.zshrc.local").exists(),
                                reason="needs the Aurora module environment")
PLUGIN_VARS = ("ERGO_PYTHON", "PYTHONPATH", "VLLM_PLUGINS")


def _zsh(script, timeout=300, **env):
    full = {k: v for k, v in os.environ.items() if k not in PLUGIN_VARS}
    full.update(PYTHONNOUSERSITE="1", **env)
    return subprocess.run(["zsh", "-c", script], capture_output=True, text=True, env=full,
                          cwd=REPO, timeout=timeout)


def _pythonpath_after_node_env(**env):
    r = _zsh(f"source {REPO}/scripts/node_env.sh; print -r -- PP=$PYTHONPATH", **env)
    return [line for line in r.stdout.splitlines() if line.startswith("PP=")][-1][3:].split(":")


@pytest.fixture(scope="module")
def plugin_less_python(tmp_path_factory):
    """A venv over the frameworks python: it sees vLLM, but has no Ergo plugin."""
    venv = tmp_path_factory.mktemp("plugin-less") / "venv"
    r = _zsh(f"source {REPO}/scripts/env.sh >/dev/null 2>&1; rehash; "
             f"python -m venv --system-site-packages --without-pip {venv}")
    assert r.returncode == 0, r.stderr
    return str(venv / "bin" / "python")


def test_installed_mode_drops_checkout_from_inherited_pythonpath():
    pp = _pythonpath_after_node_env(PYTHONPATH=f"{REPO}/plugin:/tmp/keep-me", ERGO_PYTHON="/nonexistent/python")
    assert f"{REPO}/plugin" not in pp
    assert "/tmp/keep-me" in pp


def test_checkout_mode_still_prepends_the_plugin():
    pp = _pythonpath_after_node_env(PYTHONPATH="/tmp/keep-me")
    assert pp[0] == f"{REPO}/plugin"


def test_serve_refuses_an_env_without_the_plugin(plugin_less_python):
    # MODEL=/nonexistent keeps the test short even if the guard regressed: `vllm serve` fails fast.
    r = _zsh(f"{REPO}/scripts/serve_ergo.sh", timeout=120, ERGO_PYTHON=plugin_less_python,
             PYTHONPATH=f"{REPO}/plugin", MODEL="/nonexistent")
    assert r.returncode != 0
    assert "cannot import vllm_ergo_xpu" in r.stderr
