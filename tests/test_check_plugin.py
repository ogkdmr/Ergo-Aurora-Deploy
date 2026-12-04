"""scripts/check_plugin.py: which plugin copies count as installed in the chosen env (fabricated envs,
stdlib only; real installs are in test_installed_mode.py), and which registrations count as the plugin's."""
import importlib.util
import subprocess
import sys
from importlib.metadata import PathDistribution
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "check_plugin", Path(__file__).resolve().parents[1] / "scripts" / "check_plugin.py")
check_plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_plugin)

ENTRY_POINTS = "[vllm.general_plugins]\nergo_xpu = vllm_ergo_xpu:register\n"


def plugin(root: Path, record: str | None = "vllm_ergo_xpu/__init__.py,,\n") -> Path:
    """A stub vllm_ergo_xpu package with metadata in `root`. record=None: no RECORD, like the
    checkout's hand-written dist-info. Returns the package's __init__.py."""
    (root / "vllm_ergo_xpu").mkdir(parents=True)
    (root / "vllm_ergo_xpu" / "__init__.py").write_text("")
    info = root / "vllm_ergo_xpu-0.2.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: vllm-ergo-xpu\nVersion: 0.2.0\n")
    (info / "entry_points.txt").write_text(ENTRY_POINTS)
    if record is not None:
        (info / "RECORD").write_text(record)
    return root / "vllm_ergo_xpu" / "__init__.py"


def entry_points(root: Path) -> list:
    return list(PathDistribution(root / "vllm_ergo_xpu-0.2.0.dist-info").entry_points)


def problems(origin, eps, site: Path) -> list[str]:
    return check_plugin.provenance_problems(str(origin) if origin else None, eps, {site.resolve()})


def test_accepts_a_pip_install_in_the_env(tmp_path):
    site = tmp_path / "env" / "site-packages"
    assert problems(plugin(site), entry_points(site), site) == []


def test_rejects_the_checkout_on_pythonpath(tmp_path):
    site, checkout = tmp_path / "env" / "site-packages", tmp_path / "repo" / "plugin"
    site.mkdir(parents=True)
    found = problems(plugin(checkout, record=None), entry_points(checkout), site)
    assert any(f"imports from {checkout.resolve()}" in p for p in found)
    assert any("entry point comes from" in p for p in found)


def test_rejects_a_pth_file_pointing_at_a_symlink_to_the_checkout(tmp_path):
    """Copilot's reproduction: the imported path is outside the repo, but resolves into it."""
    site, checkout = tmp_path / "env" / "site-packages", tmp_path / "repo" / "plugin"
    site.mkdir(parents=True)
    plugin(checkout, record=None)
    link = tmp_path / "elsewhere"
    link.symlink_to(checkout)
    found = problems(link / "vllm_ergo_xpu" / "__init__.py", entry_points(link), site)
    assert any(f"imports from {checkout.resolve() / 'vllm_ergo_xpu'}" in p for p in found)
    assert any(f"at {checkout.resolve() / 'vllm_ergo_xpu-0.2.0.dist-info'}, outside" in p for p in found)


def test_rejects_metadata_symlinked_from_outside_the_env(tmp_path):
    """Copilot: the entry point's location was checked as locate_file(""), the dist-info's parent, so a
    *.dist-info symlinked from outside the env passed."""
    site = tmp_path / "env" / "site-packages"
    init = plugin(site)
    meta, elsewhere = site / "vllm_ergo_xpu-0.2.0.dist-info", tmp_path / "elsewhere.dist-info"
    meta.rename(elsewhere)
    meta.symlink_to(elsewhere)
    found = problems(init, entry_points(site), site)
    assert any(f"at {elsewhere.resolve()}, outside" in p for p in found)


def test_rejects_an_entry_points_file_symlinked_from_outside(tmp_path):
    site = tmp_path / "env" / "site-packages"
    init = plugin(site)
    outside = tmp_path / "entry_points.txt"
    outside.write_text(ENTRY_POINTS)
    (site / "vllm_ergo_xpu-0.2.0.dist-info" / "entry_points.txt").unlink()
    (site / "vllm_ergo_xpu-0.2.0.dist-info" / "entry_points.txt").symlink_to(outside)
    found = problems(init, entry_points(site), site)
    assert any("entry_points.txt resolve outside it" in p for p in found)


def test_rejects_a_submodule_symlinked_from_a_checkout(tmp_path):
    """Copilot: only __init__.py was checked, while vLLM imports model.py and the others later."""
    site, checkout = tmp_path / "env" / "site-packages", tmp_path / "repo" / "plugin"
    init = plugin(site, record="vllm_ergo_xpu/__init__.py,,\nvllm_ergo_xpu/model.py,,\n")
    plugin(checkout, record=None)
    (checkout / "vllm_ergo_xpu" / "model.py").write_text("")
    (site / "vllm_ergo_xpu" / "model.py").symlink_to(checkout / "vllm_ergo_xpu" / "model.py")
    found = problems(init, entry_points(site), site)
    assert found == [f"vllm-ergo-xpu 0.2.0 at {(site / 'vllm_ergo_xpu-0.2.0.dist-info').resolve()}: "
                     f"vllm_ergo_xpu/model.py resolve outside {site.resolve()}"]


def test_rejects_a_symlinked_package_inside_the_env(tmp_path):
    site, checkout = tmp_path / "env" / "site-packages", tmp_path / "repo" / "plugin"
    plugin(site)
    plugin(checkout, record=None)
    (site / "vllm_ergo_xpu" / "__init__.py").unlink()
    (site / "vllm_ergo_xpu").rmdir()
    (site / "vllm_ergo_xpu").symlink_to(checkout / "vllm_ergo_xpu")
    found = problems(site / "vllm_ergo_xpu" / "__init__.py", entry_points(site), site)
    assert found == [f"vllm_ergo_xpu imports from {checkout.resolve() / 'vllm_ergo_xpu'}, outside {site.resolve()}",
                     f"vllm-ergo-xpu 0.2.0 at {(site / 'vllm_ergo_xpu-0.2.0.dist-info').resolve()}: "
                     f"vllm_ergo_xpu/__init__.py resolve outside {site.resolve()}"]


def test_rejects_an_editable_install(tmp_path):
    """The metadata is in the env, but the code is imported from the checkout through a .pth."""
    site, checkout = tmp_path / "env" / "site-packages", tmp_path / "repo" / "plugin"
    site.mkdir(parents=True)
    info = site / "vllm_ergo_xpu-0.2.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: vllm-ergo-xpu\nVersion: 0.2.0\n")
    (info / "entry_points.txt").write_text(ENTRY_POINTS)
    (info / "RECORD").write_text("__editable__.vllm_ergo_xpu-0.2.0.pth,,\n")
    found = problems(plugin(checkout, record=None), entry_points(site), site)
    assert any("imports from" in p for p in found)
    assert any("RECORD does not list" in p for p in found)


def test_rejects_a_copy_in_the_parent_env(tmp_path):
    """--system-site-packages: a copy installed in the frameworks env is not this env's."""
    site, parent = tmp_path / "venv" / "site-packages", tmp_path / "frameworks" / "site-packages"
    site.mkdir(parents=True)
    found = problems(plugin(parent), entry_points(parent), site)
    assert any("imports from" in p for p in found) and any("entry point comes from" in p for p in found)


def test_requires_exactly_one_entry_point_and_an_importable_package(tmp_path):
    site = tmp_path / "env" / "site-packages"
    init = plugin(site)
    assert any("0 ergo_xpu entry points" in p for p in problems(init, [], site))
    other = tmp_path / "other"
    plugin(other)
    assert any("2 ergo_xpu entry points" in p for p in problems(init, entry_points(site) + entry_points(other), site))
    assert problems(None, entry_points(site), site) == ["vllm_ergo_xpu is not importable"]


def test_provenance_names_the_code_this_python_imports():
    """What bench.py records: from a checkout, its git revision; installed, the distribution and its source."""
    import vllm_ergo_xpu

    info = check_plugin.plugin_provenance()
    init = Path(vllm_ergo_xpu.__file__).resolve()
    assert (info["version"], info["path"]) == (vllm_ergo_xpu.__version__, str(init.parent))
    repo = Path(__file__).resolve().parents[1]
    if init.parent.parent == repo / "plugin":  # PYTHONPATH=plugin: no installed distribution
        assert info["distribution"] is None
        assert info["revision"] == subprocess.check_output(
            ["git", "-C", str(repo), "describe", "--always", "--dirty"], text=True).strip()
    else:  # installed (CI): the distribution whose RECORD lists the imported code. Its source is whatever
        # pip recorded: file:// for a local directory, https:// for a VCS install, nothing from an index.
        assert info["distribution"] == str(init.parent.parent)


def test_provenance_of_a_plugin_from_before_version_numbers(monkeypatch):
    import vllm_ergo_xpu

    monkeypatch.delattr(vllm_ergo_xpu, "__version__")
    assert check_plugin.plugin_provenance()["version"] is None


def test_provenance_reads_the_commit_pip_recorded_for_a_git_install(tmp_path):
    plugin(tmp_path)
    info = tmp_path / "vllm_ergo_xpu-0.2.0.dist-info"
    (info / "direct_url.json").write_text(
        '{"url": "https://github.com/ogkdmr/Ergo-Aurora-Deploy", "vcs_info": {"vcs": "git", "commit_id": "abc123"}}')
    pip = check_plugin.direct_url(PathDistribution(info))
    assert pip["vcs_info"]["commit_id"] == "abc123"
    assert check_plugin.git_revision(tmp_path) is None  # not a checkout of this repo


def test_each_registered_name_must_be_this_plugins_object():
    class Ours:
        pass

    class Theirs:
        pass

    expected = {"tokenizer ergo": Ours}
    assert check_plugin.implementation_problems({"tokenizer ergo": Ours}, expected) == []
    (theirs,) = check_plugin.implementation_problems({"tokenizer ergo": Theirs}, expected)
    assert theirs.startswith("the tokenizer ergo is ") and theirs.endswith("Theirs, not this plugin's "
                                                                           f"{__name__}.{Ours.__qualname__}")
    (missing,) = check_plugin.implementation_problems({"tokenizer ergo": ValueError("not registered")}, expected)
    assert missing == "vLLM cannot load the tokenizer ergo: ValueError: not registered"


def test_registration_check_rejects_another_plugins_implementations():
    """Copilot: only names were checked. register() keeps a name that something registered first, so a
    competing ErgoForCausalLM or `ergo` tokenizer passed."""
    pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_plugin.py"
    code = ("from vllm import ModelRegistry\n"
            "from vllm.tokenizers.registry import TokenizerRegistry\n"
            "ModelRegistry.register_model('ErgoForCausalLM', 'json:JSONDecoder')\n"
            "TokenizerRegistry.register('ergo', 'json', 'JSONEncoder')\n"
            "import runpy, sys\n"
            f"sys.argv = ['check_plugin.py']\nrunpy.run_path({str(script)!r}, run_name='__main__')\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 1, r.stdout + r.stderr
    fails = [line for line in r.stdout.splitlines() if line.startswith("FAIL")]
    assert fails == ["FAIL the model ErgoForCausalLM is json.decoder.JSONDecoder, "
                     "not this plugin's vllm_ergo_xpu.model.ErgoForCausalLM",
                     "FAIL the tokenizer ergo is json.encoder.JSONEncoder, "
                     "not this plugin's vllm_ergo_xpu.tokenizer.ErgoTokenizer"]  # the other names are the plugin's
