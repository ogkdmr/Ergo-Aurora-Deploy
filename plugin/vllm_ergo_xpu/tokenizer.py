# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM PR #71117 (vllm/tokenizers/ergo.py), Copyright contributors to the vLLM project.
"""SentencePiece tokenizer of Ergo models (`tokenizer_mode="ergo"`).

Ergo frames chat turns with SentencePiece CONTROL pieces, which text never
encodes to. Decoding keeps them as their piece text unless special tokens are
skipped, so the output parser can find them.
"""
from collections.abc import Sequence
from pathlib import Path
from typing import Any, overload

import sentencepiece as spm
from transformers import BatchEncoding

from vllm.tokenizers.protocol import TokenizerLike

TOKENIZER_FILE = "tokenizer.model"

INTERACTION_START = "<ctrl0>"
REASONING_START = "<ctrl1>"
REASONING_END = "<ctrl2>"
FUNCTION_START = "<ctrl3>"
FUNCTION_END = "<ctrl4>"
INTERACTION_END = "<ctrl100>"
CONTROL_PIECES = (INTERACTION_START, REASONING_START, REASONING_END,
                  FUNCTION_START, FUNCTION_END, INTERACTION_END)


class ErgoTokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, path_or_repo_id: str | Path, *args, trust_remote_code: bool = False,
                        revision: str | None = None, download_dir: str | None = None,
                        **kwargs) -> "ErgoTokenizer":
        path = Path(path_or_repo_id)
        if path.is_dir():
            model_file = str(path / TOKENIZER_FILE)
        else:
            from vllm.transformers_utils.repo_utils import hf_api

            model_file = hf_api().hf_hub_download(repo_id=str(path_or_repo_id), filename=TOKENIZER_FILE,
                                                  revision=revision, cache_dir=download_dir)
        return cls(model_file, truncation_side=kwargs.get("truncation_side", "left"))

    def __init__(self, model_file: str, truncation_side: str = "left") -> None:
        self.sp = spm.SentencePieceProcessor(model_file=model_file)
        self._truncation_side = truncation_side
        n = self.sp.get_piece_size()
        self._pieces = [self.sp.id_to_piece(i) for i in range(n)]
        self._vocab = {piece: i for i, piece in enumerate(self._pieces)}
        self._special_ids = [i for i in range(n) if self.sp.is_control(i) or self.sp.is_unknown(i)]
        self._special_id_set = frozenset(self._special_ids)
        self._special_tokens = [self._pieces[i] for i in self._special_ids]
        self._max_chars_per_token = max(len(piece) for piece in self._pieces)

        missing = [p for p in CONTROL_PIECES if not self._is_control_piece(p)]
        if missing:
            raise ValueError(f"Ergo tokenizer is missing CONTROL pieces: {missing}")
        self.control_ids = {p: self.sp.piece_to_id(p) for p in CONTROL_PIECES}

    def _is_control_piece(self, piece: str) -> bool:
        i = self.sp.piece_to_id(piece)
        return self.sp.id_to_piece(i) == piece and self.sp.is_control(i)

    def num_special_tokens_to_add(self) -> int:
        return 0

    # The tokenizer does not change after load, so what it derives from the model is built once and shared, as
    # vLLM's cached HF and Mistral tokenizers share theirs: callers must not modify the vocab or these lists. A fresh
    # get_vocab() copied 262K entries, twice per parser (#20).
    @property
    def all_special_tokens(self) -> list[str]:
        return self._special_tokens

    @property
    def all_special_ids(self) -> list[int]:
        return self._special_ids

    @property
    def bos_token_id(self) -> int:
        return self.sp.bos_id()

    @property
    def eos_token_id(self) -> int:
        return self.sp.eos_id()

    @property
    def pad_token_id(self) -> int:
        return self.sp.pad_id()

    @property
    def is_fast(self) -> bool:
        return False

    @property
    def vocab_size(self) -> int:
        return len(self._pieces)

    @property
    def max_token_id(self) -> int:
        return len(self._pieces) - 1

    @property
    def max_chars_per_token(self) -> int:
        return self._max_chars_per_token

    @property
    def truncation_side(self) -> str:
        return self._truncation_side

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> dict[str, int]:
        return self._vocab

    def get_added_vocab(self) -> dict[str, int]:
        # Nothing is added on top of the SentencePiece model; CONTROL pieces
        # are rendered by `convert_tokens_to_string` itself.
        return {}

    def _truncate(self, ids: list[int], max_length: int | None) -> list[int]:
        if max_length is None or len(ids) <= max_length:
            return ids
        return ids[len(ids) - max_length:] if self._truncation_side == "left" else ids[:max_length]

    def encode(self, text: str, truncation: bool | None = None, max_length: int | None = None,
               add_special_tokens: bool = True) -> list[int]:
        ids = self.sp.encode(text, out_type=int)  # Ergo prompts never start with BOS.
        return self._truncate(ids, max_length) if truncation else ids

    def __call__(self, text: str | list[str], text_pair: str | None = None, add_special_tokens: bool = True,
                 truncation: bool = False, max_length: int | None = None) -> BatchEncoding:
        if text_pair is not None:
            raise ValueError("Ergo tokenizer does not support text pairs")
        if isinstance(text, str):
            input_ids: Any = self.encode(text, truncation, max_length)
        else:
            input_ids = [self.encode(t, truncation, max_length) for t in text]
        return BatchEncoding({"input_ids": input_ids})

    def apply_chat_template(self, messages: list, tools: list[dict[str, Any]] | None = None,
                            **kwargs) -> list[int]:
        from .renderer import encode_ergo_messages

        return encode_ergo_messages(
            messages, self, tools=tools, thinking=resolve_thinking(kwargs),
            add_generation_prompt=kwargs.get("add_generation_prompt", True),
            continue_final_message=bool(kwargs.get("continue_final_message")))

    @overload
    def convert_tokens_to_ids(self, tokens: str) -> int: ...

    @overload
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]: ...

    def convert_tokens_to_ids(self, tokens: str | list[str]) -> int | list[int]:
        if isinstance(tokens, str):
            return self.sp.piece_to_id(tokens)
        return [self.sp.piece_to_id(t) for t in tokens]

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        parts: list[str] = []
        run: list[str] = []
        for token in tokens:
            i = self._vocab.get(token)
            if i is not None and i in self._special_id_set:
                if run:
                    parts.append(self.sp.decode_pieces(run))
                    run = []
                parts.append(token)
            else:
                run.append(token)
        if run:
            parts.append(self.sp.decode_pieces(run))
        return "".join(parts)

    def convert_ids_to_tokens(self, ids: Sequence[int], skip_special_tokens: bool = False) -> list[str]:
        return [self._pieces[i] for i in ids if not (skip_special_tokens and i in self._special_id_set)]

    def decode(self, ids: Sequence[int] | int, skip_special_tokens: bool = False) -> str:
        if isinstance(ids, int):
            ids = [ids]
        return self.convert_tokens_to_string(self.convert_ids_to_tokens(ids, skip_special_tokens))


def resolve_thinking(chat_template_kwargs: dict[str, Any]) -> bool:
    """Ergo reasons unless the request turns `thinking` / `enable_thinking` off."""
    thinking = chat_template_kwargs.get("thinking")
    if thinking is None:
        thinking = chat_template_kwargs.get("enable_thinking")
    return True if thinking is None else bool(thinking)
