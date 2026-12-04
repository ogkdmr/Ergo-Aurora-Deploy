"""Fixtures for the CPU-only chat tests (no XPU, no model weights).

`tiny` is a small SentencePiece model trained like the released one (CONTROL framing
pieces, byte fallback), as in vLLM PR #71117's tests. `ergo` is the real tokenizer from
$MODEL; tests using it are skipped when tokenizer.model is missing. All of them run vLLM's own
tokenizer, renderer and parser code, so each test module skips itself where vLLM is not installed
(e.g. CI). This file imports neither vLLM nor sentencepiece at load time: pytest loads it before
collection when tests/chat is named on the command line, and a skip raised here would crash it.
"""
from __future__ import annotations

import io
import os
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from vllm_ergo_xpu.tokenizer import ErgoTokenizer

MODEL = os.environ.get("MODEL", "/lus/flare/projects/ModCon/ogokdemir/models/Ergo")
_CORPUS = [
    "the quick fox jumps over the lazy dog",
    "System User Assistant CodeExecutor",
    "brown now sunny 21C",
    '{"name":"f","arguments":{"x":1}}',
    "The tool definition is:",
    "你好 世界",
]


def make_tiny_tokenizer(directory: Path, control_symbols=None) -> ErgoTokenizer:
    import sentencepiece as spm

    from vllm_ergo_xpu.tokenizer import CONTROL_PIECES, ErgoTokenizer

    symbols = CONTROL_PIECES if control_symbols is None else control_symbols
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(_CORPUS * 50), model_writer=model, vocab_size=400, model_type="bpe",
        add_dummy_prefix=False, normalization_rule_name="identity", remove_extra_whitespaces=False,
        byte_fallback=True, control_symbols=list(symbols), pad_id=0, eos_id=1, bos_id=2, unk_id=3,
        hard_vocab_limit=False, character_coverage=1.0, minloglevel=2)
    (directory / "tokenizer.model").write_bytes(model.getvalue())
    return ErgoTokenizer.from_pretrained(directory)


def ctrl(tokenizer: ErgoTokenizer, n: int) -> int:
    return tokenizer.control_ids[f"<ctrl{n}>"]


def ids_of(tokenizer: ErgoTokenizer, *parts: str | int) -> list[int]:
    """Token ids of text spans and `<ctrlN>` ids (given as N)."""
    ids: list[int] = []
    for part in parts:
        ids += [ctrl(tokenizer, part)] if isinstance(part, int) else tokenizer.encode(part)
    return ids


def need_model_file(name: str) -> str:
    path = os.path.join(MODEL, name)
    if not os.path.isfile(path):
        pytest.skip(f"needs {path}")
    return path


@pytest.fixture(scope="session")
def tiny(tmp_path_factory) -> ErgoTokenizer:
    return make_tiny_tokenizer(tmp_path_factory.mktemp("ergo"))


@pytest.fixture(scope="session")
def ergo() -> ErgoTokenizer:
    from vllm_ergo_xpu.tokenizer import ErgoTokenizer

    need_model_file("tokenizer.model")
    return ErgoTokenizer.from_pretrained(MODEL)
