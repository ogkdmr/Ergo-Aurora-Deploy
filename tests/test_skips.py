"""Tests that need vLLM skip cleanly where it is missing, even when selected directly: `pytest tests/chat`
loads tests/chat/conftest.py before collection, where a skip used to crash pytest with a traceback
(Copilot on PR #18). vLLM is hidden through sys.modules, so this also runs where it is installed."""
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
# With None in sys.modules, `import vllm` raises ModuleNotFoundError, as if it were not installed.
WITHOUT_VLLM = "import sys; sys.modules['vllm'] = None; import pytest; sys.exit(pytest.main(sys.argv[1:]))"


def test_chat_tests_skip_without_vllm_when_selected_directly():
    r = subprocess.run([sys.executable, "-c", WITHOUT_VLLM, "-q", "-rs", "-p", "no:cacheprovider", "tests/chat"],
                       cwd=REPO, capture_output=True, text=True, timeout=300)
    # Every module skips at import, so pytest collects no test items and exits 5; `pytest tests` exits 0.
    assert r.returncode == pytest.ExitCode.NO_TESTS_COLLECTED, r.stdout + r.stderr
    modules = len(list((REPO / "tests" / "chat").glob("test_*.py")))   # one module-level skip each
    assert f"{modules} skipped" in r.stdout and "needs vLLM" in r.stdout
    assert "Traceback" not in r.stdout + r.stderr
