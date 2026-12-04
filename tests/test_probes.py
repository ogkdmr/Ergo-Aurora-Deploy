"""Pass/fail logic of the endpoint probes (scripts/probe_api.py, scripts/kv_probe.py). Stdlib only."""
import importlib.util
import io
import itertools
import math
import os
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe_api, kv_probe = load("probe_api"), load("kv_probe")


@pytest.mark.parametrize("text, ok", [
    ("391", True), (" 391.\n", True),
    ("391!", False), ("The answer is 391.", False), ("3910", False), ("", False), (None, False)])
def test_exact_accepts_only_the_bare_answer(text, ok):
    assert probe_api.exact(text) is ok


def test_leaked_flags_control_tokens_in_any_text():
    assert not probe_api.leaked("391", None, "")
    assert probe_api.leaked("391<ctrl100>")
    assert probe_api.leaked(None, "<eos>")
    assert probe_api.leaked("<bos>Hello")


def test_tool_call_names_and_arguments_feed_the_leak_check():
    calls = [{"id": "a", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}, {"id": "b"}]
    assert probe_api.call_texts(calls) == ["get_weather", '{"city": "Paris"}', None, None]
    assert not probe_api.leaked(*probe_api.call_texts(calls))
    calls[0]["function"]["arguments"] += "<ctrl4>"
    assert probe_api.leaked(*probe_api.call_texts(calls))


METRICS = """\
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="ergo"} 0.054
# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total{engine="0",model_name="ergo"} 3.0
vllm:num_preemptions_created{engine="0",model_name="ergo"} 1.7649e+09
vllm:num_requests_running{engine="0",model_name="ergo"} 16.0
"""


def test_metrics_reads_vllm_prometheus_text(monkeypatch):
    urls = []

    def urlopen(url, timeout):
        urls.append(url)
        return io.BytesIO(METRICS.encode())

    monkeypatch.setattr(kv_probe.urllib.request, "urlopen", urlopen)
    m = kv_probe.metrics("http://node:8000")
    assert urls == ["http://node:8000/metrics"]
    assert (m["kv"], m["preempt"], m["running"]) == (0.054, 3.0, 16.0)
    assert math.isnan(m["waiting"])  # not exported: NaN, not an error


def test_prompts_of_a_level_share_no_kv_block():
    """Each concurrent request must be a distinct context from the first token on, or prefix caching
    would make a level of k requests hold fewer than k contexts."""
    level = [kv_probe.prompt(1000, 1000 * 16 + i) for i in range(16)]  # as main() builds level 16
    assert len(level[0].split()) == 2 + 1000  # "Document <seed>:" and the words
    shared = max(len(os.path.commonprefix(pair)) for pair in itertools.combinations(level, 2))
    assert shared < 16  # characters, so fewer than one 16-token KV block
