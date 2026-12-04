"""scripts/data/quality_prompts.jsonl, the fixed prompt set of scripts/quality_probe.py: its shape, and (where
vLLM and the checkpoint's tokenizer.model exist) its token counts under the plugin's own chat renderer."""
import json
import os
from collections import Counter
from pathlib import Path

import pytest

PROMPTS = Path(__file__).resolve().parents[1] / "scripts" / "data" / "quality_prompts.jsonl"
MODEL = os.environ.get("MODEL", "/lus/flare/projects/ModCon/ogokdemir/models/Ergo")
ROLES = {"system", "user", "assistant", "tool"}


def prompts():
    return [json.loads(line) for line in PROMPTS.read_text().splitlines()]


def test_the_set_covers_every_kind_once_per_id():
    ps = prompts()
    assert len(ps) == 24 and len({p["id"] for p in ps}) == 24
    kinds = Counter(p["category"] for p in ps)
    assert all(kinds[k] >= 4 for k in ("code", "math", "prose", "tool", "long")), kinds
    for p in ps:
        assert p["messages"] and all(m["role"] in ROLES for m in p["messages"]), p["id"]
        assert p["messages"][-1]["role"] in ("user", "tool"), p["id"]   # the model answers next
        for tool in p.get("tools", []):
            assert tool["type"] == "function" and {"name", "parameters"} <= set(tool["function"]), p["id"]
    assert sum("tools" in p for p in ps) >= 3
    assert any(m["role"] == "tool" for p in ps for m in p["messages"])        # a tool result to continue from
    assert any(m["role"] == "system" for p in ps for m in p["messages"])      # and a caller's system prompt


def test_long_prompts_are_long_by_size():
    """A rough bound without the tokenizer (prose is ~3.5 characters per token, the digit-heavy CSV ~1.1);
    the next test checks the exact 2K-8K tokens where the tokenizer is available."""
    sizes = {p["id"]: len(json.dumps(p["messages"])) for p in prompts() if p["category"] == "long"}
    assert len(sizes) >= 4 and min(sizes.values()) > 7_000 and max(sizes.values()) < 34_000, sizes


def test_rendered_lengths_with_the_real_tokenizer():
    """The exact prompt tokens, as the server's renderer makes them (thinking off, as quality_probe sends)."""
    pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
    if not os.path.isfile(f"{MODEL}/tokenizer.model"):
        pytest.skip(f"needs {MODEL}/tokenizer.model")
    from vllm_ergo_xpu.renderer import encode_ergo_messages
    from vllm_ergo_xpu.tokenizer import ErgoTokenizer

    tok = ErgoTokenizer.from_pretrained(MODEL)
    n = {p["id"]: len(encode_ergo_messages(p["messages"], tok, tools=p.get("tools"), thinking=False))
         for p in prompts()}
    long_ids = [p["id"] for p in prompts() if p["category"] == "long"]
    assert all(2_000 <= n[i] <= 8_000 for i in long_ids), n
    assert all(n[i] < 400 for i in n if i not in long_ids), n
    assert max(n.values()) + 128 <= 16_384   # fits any server started with --max-model-len 16384 or more
