"""Installed mode (ERGO_PYTHON) must never fall back to the checkout's plugin.

Regression (Copilot on PR #18): with an inherited PYTHONPATH=<repo>/plugin, installed mode
only skipped *prepending* the checkout, so Python still imported it and the `installed`
probe could pass even if the selected env lacked the plugin. Needs the Aurora login
environment (the scripts `module load frameworks`); skipped elsewhere. The plugin-related
variables are set explicitly in every test, never inherited from the caller."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not Path("/etc/zsh.zshrc.local").exists(),
                                reason="needs the Aurora module environment")
PLUGIN_VARS = ("ERGO_PYTHON", "PYTHONPATH", "VLLM_PLUGINS")


def _zsh(script, timeout=300, cwd=REPO, **env):
    full = {k: v for k, v in os.environ.items() if k not in PLUGIN_VARS}
    full.update(PYTHONNOUSERSITE="1", **env)
    return subprocess.run(["zsh", "-c", script], capture_output=True, text=True, env=full,
                          cwd=cwd, timeout=timeout)


def _pythonpath_after_node_env(**env):
    r = _zsh(f"source {REPO}/scripts/node_env.sh; print -r -- PP=$PYTHONPATH", **env)
    return [line for line in r.stdout.splitlines() if line.startswith("PP=")][-1][3:].split(":")


def _venv(path):
    """A venv over the frameworks python: it sees vLLM, but has no Ergo plugin. Returns its python."""
    r = _zsh(f"source {REPO}/scripts/env.sh >/dev/null 2>&1; rehash; "
             f"python -m venv --system-site-packages --without-pip {path}")
    assert r.returncode == 0, r.stderr
    return path / "bin" / "python"


@pytest.fixture(scope="module")
def plugin_less_python(tmp_path_factory):
    return str(_venv(tmp_path_factory.mktemp("plugin-less") / "venv"))


def _install(tmp):
    """A venv with the plugin pip-installed, built from a copy of the source (keeps build/ out of the repo)."""
    src = tmp / "src"
    shutil.copytree(REPO / "plugin" / "vllm_ergo_xpu", src / "plugin" / "vllm_ergo_xpu",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", "LICENSE"):
        shutil.copy(REPO / name, src / name)
    python = _venv(tmp / "venv")
    r = _zsh(f"source {REPO}/scripts/env.sh >/dev/null 2>&1; rehash; "
             f"python -m pip --python {python} install -q --no-deps --no-build-isolation {src}")
    assert r.returncode == 0, r.stderr
    return python


@pytest.fixture(scope="module")
def installed_python(tmp_path_factory):
    return str(_install(tmp_path_factory.mktemp("installed")))


def test_installed_mode_drops_only_this_checkouts_plugin_dir(tmp_path):
    """Entries that resolve to <repo>/plugin go, also through a symlink or with a trailing slash. All
    others stay, even a shared directory that has a vllm_ergo_xpu package next to the env's others."""
    (tmp_path / "link").symlink_to(REPO / "plugin")
    shared = tmp_path / "shared"
    (shared / "vllm_ergo_xpu").mkdir(parents=True)
    (shared / "vllm_ergo_xpu" / "__init__.py").write_text("")
    pp = _pythonpath_after_node_env(PYTHONPATH=f"{tmp_path}/link:{REPO}/plugin/:{shared}:/tmp/keep-me",
                                    ERGO_PYTHON="/nonexistent/python")
    assert pp == [str(shared), "/tmp/keep-me"]


def test_checkout_mode_still_prepends_the_plugin():
    pp = _pythonpath_after_node_env(PYTHONPATH="/tmp/keep-me")
    assert pp[0] == f"{REPO}/plugin"


def test_node_sh_runs_ergo_python_when_set(installed_python, tmp_path):
    script = f"{REPO}/scripts/node.sh {tmp_path}/log -c 'import sys; print(sys.executable)'"
    _zsh(script, ERGO_PYTHON=installed_python)
    assert (tmp_path / "log").read_text().splitlines()[-2:] == [installed_python, "### EXIT 0"]
    _zsh(script)
    assert "/frameworks/" in (tmp_path / "log").read_text()


def test_node_sh_refuses_installed_mode_when_the_preflight_fails(installed_python, tmp_path):
    """Copilot: node.sh kept other PYTHONPATH entries but, unlike serve_ergo.sh, ran no preflight, so
    another checkout there ran instead of the env's plugin. Nothing may run then."""
    other = tmp_path / "other" / "plugin"
    shutil.copytree(REPO / "plugin", other, ignore=shutil.ignore_patterns("__pycache__"))
    marker = tmp_path / "ran"
    _zsh(f"{REPO}/scripts/node.sh {tmp_path}/log -c 'open(\"{marker}\", \"w\")'",
         ERGO_PYTHON=installed_python, PYTHONPATH=str(other))
    log = (tmp_path / "log").read_text()
    assert f"FAIL vllm_ergo_xpu imports from {other.resolve() / 'vllm_ergo_xpu'}," in log
    assert log.splitlines()[-1].startswith("### EXIT 1") and not marker.exists()


def test_node_sh_drops_a_relative_pythonpath_entry_to_the_checkout(installed_python, tmp_path):
    """Copilot: run from another directory with PYTHONPATH=plugin, node.sh filtered the entry as <cwd>/plugin
    but then ran python in the repo, where it means the checkout. The log path stays the caller's."""
    _zsh(f"{REPO}/scripts/node.sh log -c 'import vllm_ergo_xpu; print(vllm_ergo_xpu.__file__)'",
         cwd=tmp_path, ERGO_PYTHON=installed_python, PYTHONPATH="plugin")
    imported, exit_line = (tmp_path / "log").read_text().splitlines()[-2:]
    assert imported.startswith(str(Path(installed_python).parents[1])) and exit_line == "### EXIT 0"


def _serve(python, **env):
    # MODEL=/nonexistent keeps the test short even if the guard regressed: `vllm serve` fails fast.
    return _zsh(f"{REPO}/scripts/serve_ergo.sh", timeout=120, ERGO_PYTHON=python, MODEL="/nonexistent", **env)


def test_serve_refuses_an_env_without_the_plugin(plugin_less_python):
    r = _serve(plugin_less_python, PYTHONPATH=f"{REPO}/plugin")
    assert r.returncode != 0
    assert "FAIL vllm_ergo_xpu is not importable" in r.stderr and "FATAL" in r.stderr


def test_serve_refuses_a_pth_file_pointing_at_a_symlinked_checkout(tmp_path):
    """Copilot's bypass of the first guard: the import path is outside the repo but resolves into it."""
    python = _venv(tmp_path / "venv")
    (tmp_path / "link").symlink_to(REPO / "plugin")
    site = next((tmp_path / "venv" / "lib").glob("python3*/site-packages"))
    (site / "checkout.pth").write_text(f"{tmp_path / 'link'}\n")
    r = _serve(str(python))
    assert r.returncode != 0
    assert f"FAIL vllm_ergo_xpu imports from {REPO / 'plugin' / 'vllm_ergo_xpu'}," in r.stderr


def test_check_accepts_the_plugin_installed_in_the_env(installed_python):
    r = _zsh(f"source {REPO}/scripts/env.sh >/dev/null 2>&1; rehash; "
             f"{installed_python} {REPO}/scripts/check_plugin.py --installed")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "OK vLLM" in r.stdout and "installed in this environment" in r.stdout
    assert str(Path(installed_python).parents[1]) in r.stdout  # provenance line: the venv's site-packages


def test_check_sees_a_pythonpath_checkout_in_safe_path_mode(installed_python, tmp_path):
    """Copilot: with PYTHONSAFEPATH=1, sys.path[0] is the first PYTHONPATH entry, not the script's directory.
    The check overwrote it and missed another checkout there, which `python -m vllm...` would import."""
    other = tmp_path / "other" / "plugin"
    shutil.copytree(REPO / "plugin", other, ignore=shutil.ignore_patterns("__pycache__"))
    r = _zsh(f"source {REPO}/scripts/env.sh >/dev/null 2>&1; rehash; PYTHONPATH={other}:$PYTHONPATH "
             f"PYTHONSAFEPATH=1 {installed_python} {REPO}/scripts/check_plugin.py --installed")
    assert r.returncode == 1, r.stdout
    assert f"FAIL vllm_ergo_xpu imports from {other.resolve() / 'vllm_ergo_xpu'}," in r.stdout


def test_cpu_provenance_test_passes_for_an_install_without_direct_url(tmp_path):
    """Copilot: the CPU provenance test assumed pip's direct_url.json with a file:// source, which an
    index install lacks and a VCS install records as https://. Run it against such an install."""
    python = _install(tmp_path)
    next((tmp_path / "venv" / "lib").glob("python3*/site-packages/vllm_ergo_xpu-*.dist-info/direct_url.json")).unlink()
    test = f"{REPO}/tests/test_check_plugin.py::test_provenance_names_the_code_this_python_imports"
    r = _zsh(f"source {REPO}/scripts/env.sh >/dev/null 2>&1; rehash; {python} -m pytest -q -p no:cacheprovider {test}",
             cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr


def test_provenance_of_the_installed_plugin(installed_python):
    """bench.py's record for an installed plugin: the venv's distribution and the source it came from."""
    r = _zsh(f"cd {REPO}/scripts; {installed_python} -c "
             "'import json; from check_plugin import plugin_provenance; print(json.dumps(plugin_provenance()))'")
    info = json.loads(r.stdout.strip().splitlines()[-1])
    site = next((Path(installed_python).parents[1] / "lib").glob("python3*/site-packages"))
    assert info["path"] == str(site / "vllm_ergo_xpu") and info["distribution"] == str(site)
    assert info["source"].startswith("file://") and info["source"].endswith("/src")
    assert info["revision"] is None  # a plain directory install: pip records no commit
