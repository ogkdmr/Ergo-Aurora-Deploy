"""scripts/bench.py end to end with a fake LLM (no XPU): the JSON it writes. Needs vLLM, and the checkpoint's
tokenizer.model, which run_ergo.py loads at import; skipped elsewhere."""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
REPO = Path(__file__).resolve().parents[1]
MODEL = os.environ.get("MODEL", "/lus/flare/projects/ModCon/ogokdemir/models/Ergo")
pytestmark = pytest.mark.skipif(not os.path.isfile(f"{MODEL}/tokenizer.model"),
                                reason=f"needs {MODEL}/tokenizer.model")


class FakeLLM:
    """Returns max_tokens zeros per prompt and takes 0.1 ms per token, so latencies are positive."""

    def __init__(self, **kwargs):
        pass

    def generate(self, prompts, params, use_tqdm=False):
        time.sleep(1e-4 * params.max_tokens)
        return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[0] * params.max_tokens)]) for _ in prompts]


@pytest.fixture
def bench(monkeypatch, tmp_path):
    """bench.main() with the fake LLM; run() returns the JSON it wrote."""
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import bench

    monkeypatch.setattr(bench, "LLM", FakeLLM)
    out = tmp_path / "bench.json"

    def run():
        monkeypatch.setattr(sys, "argv", ["bench.py", "--out", str(out), "--batches", "1", "--prefill-lens", ""])
        bench.main()
        return json.loads(out.read_text())

    bench.run = run
    return bench


def test_bench_records_a_plugin_from_before_version_numbers(bench, monkeypatch):
    """Copilot: benchmarking a plugin checkout without __version__ raised after the model had started."""
    monkeypatch.delattr(bench.vllm_ergo_xpu, "__version__")
    res = bench.run()
    assert res["versions"]["vllm_ergo_xpu"] is None and res["plugin"]["version"] is None
    assert res["decode"][0]["batch"] == 1  # and the benchmark ran


def test_bench_startup_time_excludes_the_provenance_lookups(bench, monkeypatch):
    """Copilot: plugin_provenance() (git, metadata scans) ran before startup_s was taken. Inside the lookup,
    bench's clock jumps 100 s, so no scheduling pause in the real startup can blur the two."""
    jump = [0.0]
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: time.perf_counter() + jump[0],
                                                       sleep=time.sleep))

    def slow_provenance():
        jump[0] += 100.0
        return {}

    monkeypatch.setattr(bench, "plugin_provenance", slow_provenance)
    assert bench.run()["startup_s"] < 50  # the fake LLM starts at once
