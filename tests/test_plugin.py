"""Packaging and registration: the entry point vLLM discovers, the hand-written checkout metadata and
the vLLM version guard. Most register() tests need vLLM; the rest need only the plugin's own imports."""
import logging
import sys
import tomllib
import types
from importlib.metadata import PathDistribution, entry_points
from pathlib import Path

import pytest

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


@pytest.mark.parametrize("version", [
    "0.26.1.dev0+g568afb3a1.d20260803",  # frameworks/2026.1.0
    "0.26.0", "0.26.0rc1", "0.26.3"])
def test_supports_vllm_0_26(version):
    assert vllm_ergo_xpu.supports_vllm(version)


@pytest.mark.parametrize("version", ["0.25.2", "0.27.0", "0.27.0.dev0", "1.26.0", "unknown", "", None, 0.26])
def test_rejects_other_vllm(version):
    assert not vllm_ergo_xpu.supports_vllm(version)


def test_a_non_string_version_is_unsupported_with_any_packaging(monkeypatch):
    """packaging 26.3 raises InvalidVersion for a non-string, but 26.0 raises TypeError; the guard must not."""
    import packaging.version

    class AsInPackaging26(packaging.version.Version):
        def __init__(self, version):
            if not isinstance(version, str):
                raise TypeError(f"expected string or bytes-like object, got {type(version).__name__!r}")
            super().__init__(version)

    monkeypatch.setattr(packaging.version, "Version", AsInPackaging26)
    assert not vllm_ergo_xpu.supports_vllm(None) and not vllm_ergo_xpu.supports_vllm(0.26)
    assert vllm_ergo_xpu.supports_vllm("0.26.1.dev0+g568afb3a1.d20260803")


@pytest.fixture
def plugin_log(caplog):
    """Records of the plugin's logger. It sits under vLLM's logger, which does not propagate to the root
    logger where caplog listens, so caplog's handler is attached to it directly. vLLM, if installed, is
    imported first: its logging setup resets the handlers of the loggers under "vllm"."""
    try:
        import vllm  # noqa: F401
    except ImportError:
        pass
    caplog.set_level(logging.INFO, logger=vllm_ergo_xpu.logger.name)
    vllm_ergo_xpu.logger.addHandler(caplog.handler)
    yield caplog
    vllm_ergo_xpu.logger.removeHandler(caplog.handler)


def test_register_logs_versions_and_warns_off_range(plugin_log, monkeypatch):
    vllm = pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")

    # Pin both versions: the installed vLLM may itself be unsupported (and then rightly warns).
    monkeypatch.setattr(vllm, "__version__", "0.26.1.dev0+g568afb3a1.d20260803")
    vllm_ergo_xpu.register()
    assert not [r for r in plugin_log.records if r.levelno >= logging.WARNING]
    assert f"vllm-ergo-xpu {vllm_ergo_xpu.__version__}" in plugin_log.text and vllm.__version__ in plugin_log.text

    plugin_log.clear()
    monkeypatch.setattr(vllm, "__version__", "0.27.0")
    vllm_ergo_xpu.register()  # warns, does not raise
    (warning,) = {r.getMessage() for r in plugin_log.records if r.levelno == logging.WARNING}
    assert "vLLM 0.27.0" in warning and vllm_ergo_xpu.SUPPORTED_VLLM in warning


def test_version_warning_comes_before_any_vllm_api_import(plugin_log, monkeypatch):
    """A vLLM too different for the plugin's imports must still get the version warning first."""
    incompatible = types.ModuleType("vllm")  # a vLLM 0.27.0 without the APIs the plugin imports
    incompatible.__version__ = "0.27.0"
    monkeypatch.setitem(sys.modules, "vllm", incompatible)
    with pytest.raises(ImportError):
        vllm_ergo_xpu.register()
    (warning,) = {r.getMessage() for r in plugin_log.records if r.levelno == logging.WARNING}
    assert "vLLM 0.27.0" in warning


def test_a_vllm_without_a_version_still_gets_the_warning(plugin_log, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))  # no __version__, no APIs
    with pytest.raises(ImportError):  # from the missing APIs, after the warning
        vllm_ergo_xpu.register()
    (warning,) = {r.getMessage() for r in plugin_log.records if r.levelno == logging.WARNING}
    assert "this is vLLM unknown" in warning


def test_register_maps_model_type_ergo_to_ergo_config(monkeypatch):
    """vLLM parses config.json through transformers' AutoConfig and its own config registry.
    Other tests register ErgoConfig themselves, so the mappings are removed first."""
    pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    from vllm_ergo_xpu.config import ErgoConfig

    monkeypatch.delitem(CONFIG_MAPPING._extra_content, "ergo", raising=False)
    monkeypatch.delitem(_CONFIG_REGISTRY, "ergo", raising=False)
    vllm_ergo_xpu.register()
    assert type(AutoConfig.for_model("ergo")) is ErgoConfig
    assert _CONFIG_REGISTRY["ergo"] is ErgoConfig


def test_register_is_idempotent():
    """vLLM calls register() in every process, and tests call it again: a second call changes nothing."""
    pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
    from vllm import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.reasoning import ReasoningParserManager
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.tool_parsers import ToolParserManager

    def registered():
        return (ModelRegistry.models["ErgoForCausalLM"], MODELS_CONFIG_MAP["ErgoForCausalLM"],
                TokenizerRegistry.tokenizers["ergo"], RENDERER_REGISTRY.renderers["ergo"],
                ReasoningParserManager.lazy_parsers["ergo"], ToolParserManager.lazy_parsers["ergo"])

    vllm_ergo_xpu.register()
    first = registered()
    vllm_ergo_xpu.register()
    assert registered() == first
