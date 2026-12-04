"""Packaging: the entry point vLLM discovers, and the hand-written checkout metadata. Stdlib only."""
import tomllib
from importlib.metadata import PathDistribution, entry_points
from pathlib import Path

import vllm_ergo_xpu

REPO = Path(__file__).resolve().parents[1]


def test_entry_point_loads_register():
    """What vLLM's plugin loader finds: the installed package's metadata, or plugin/*.dist-info when
    plugin/ is on PYTHONPATH. Exactly one, even when both are present."""
    eps = [ep for ep in entry_points(group="vllm.general_plugins") if ep.name == "ergo_xpu"]
    assert len(eps) == 1, eps
    assert eps[0].load() is vllm_ergo_xpu.register


def test_checkout_dist_info_matches_pyproject():
    """plugin/vllm_ergo_xpu-<version>.dist-info is hand-written so that PYTHONPATH=plugin finds the entry
    point (pip generates its own metadata). Keep it in step with pyproject.toml and __version__."""
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    (path,) = (REPO / "plugin").glob("*.dist-info")
    dist = PathDistribution(path)
    assert dist.name == project["name"]
    assert path.name == f"vllm_ergo_xpu-{vllm_ergo_xpu.__version__}.dist-info"
    assert dist.version == vllm_ergo_xpu.__version__
    assert {(ep.group, ep.name, ep.value) for ep in dist.entry_points} == {
        (group, name, value) for group, eps in project["entry-points"].items() for name, value in eps.items()}
