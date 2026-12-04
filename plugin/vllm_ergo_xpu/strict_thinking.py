# SPDX-License-Identifier: Apache-2.0
# Ported from vLLM main (vllm/models/ergo/strict_thinking.py, PR #71117), Copyright contributors to the vLLM project.
"""Strict thinking for Ergo: while a request reasons, `<ctrl2>` is the only special id it may sample, and not
before the block has a token (`ERGO_STRICT_THINKING`, on by default).

A request reasons from its prompt's last token, an open `<ctrl1>` (the generation prompt with thinking on), until
it samples `<ctrl2>`. With thinking off the prompt ends with `<ctrl2>`, and nothing is masked; neither is anything
for a continued final message. Upstream vLLM serves Ergo with this processor whenever it uses the Ergo tokenizer
(ErgoForCausalLMConfig adds it). There it is a Model Runner V2 processor. vLLM 0.26 runs Ergo on the V1 model runner,
whose logits-processor interface this implements, and the plugin adds it the same way (`register()`).

It rules out the outputs the parser otherwise repairs (#20): a turn that ends inside reasoning (no `<ctrl2>`, Codex's
empty answers) and a call opened while reasoning (toy-027). A turn can still be cut by max_tokens while reasoning.
"""
import os
from collections.abc import Sequence

import torch

from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.sample.logits_processor import BatchUpdate, LogitsProcessor
from vllm.v1.sample.logits_processor.builtin import process_dict_updates

from . import logger
from .tokenizer import REASONING_END, REASONING_START, ErgoTokenizer

FQCN = "vllm_ergo_xpu.strict_thinking:ErgoStrictThinkingLogitsProcessor"
PLACEHOLDER = -1   # an output id that vLLM's async scheduling has not filled in yet


def enabled() -> bool:
    """`ERGO_STRICT_THINKING`: on unless it is 0."""
    return os.environ.get("ERGO_STRICT_THINKING", "1") == "1"


class _Block:
    """An open reasoning block: its request's output ids (vLLM's live list) and how far they have been read."""

    __slots__ = ("output_ids", "read")

    def __init__(self, output_ids: list[int]) -> None:
        self.output_ids, self.read = output_ids, 0


class ErgoStrictThinkingLogitsProcessor(LogitsProcessor):
    """Masks, in each row still reasoning, every special id but `<ctrl2>`, and `<ctrl2>` too while the block is
    empty. A row's block closes at the first `<ctrl2>` in its output.

    The output is read in apply(), not update_state(): with async scheduling (on by default in vLLM 0.26) the last
    sampled id is a placeholder until the model runner fills it in, just before sampling. That repair only runs
    when a custom logits processor is configured in `model_config.logits_processors`, which is why the plugin adds
    this one there, as upstream does, and not as a `vllm.logits_processors` entry point.
    """

    def __init__(self, vllm_config, device: torch.device, is_pin_memory: bool) -> None:
        from vllm.tokenizers.registry import cached_tokenizer_from_config

        tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
        if not isinstance(tokenizer, ErgoTokenizer):
            raise ValueError(f"Ergo strict thinking needs the Ergo tokenizer, not {type(tokenizer).__name__}")
        self.start_id = tokenizer.control_ids[REASONING_START]
        self.end_id = tokenizer.control_ids[REASONING_END]
        self.masked_ids = [i for i in tokenizer.all_special_ids if i != self.end_id]
        self.device = device
        self.blocks: dict[int, _Block] = {}   # batch row -> its open reasoning block
        self._built: tuple | None = None      # the rows, and which are empty, that _index masks
        self._index: tuple[torch.Tensor, torch.Tensor] | None = None
        self._neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=device)
        logger.info("Ergo strict thinking: while reasoning, %d special ids are masked, all but %s (and %s too in "
                    "an empty block)", len(self.masked_ids), REASONING_END, REASONING_END)

    def is_argmax_invariant(self) -> bool:
        return False   # it changes which token greedy decoding picks

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        process_dict_updates(self.blocks, batch_update, self._open_block)

    def _open_block(self, params, prompt_ids: list[int] | None, output_ids: list[int]) -> _Block | None:
        if not prompt_ids or prompt_ids[-1] != self.start_id:
            return None   # thinking off, a continued message, or no prompt ids (prompt embeds)
        block = _Block(output_ids)
        return None if self._closed(block) else block   # a resumed request may have closed it already

    def _closed(self, block: _Block) -> bool:
        """Whether `<ctrl2>` has come since the last read; stops at a placeholder, to read it once it is filled in."""
        ids, i = block.output_ids, block.read
        while i < len(ids) and ids[i] != PLACEHOLDER:
            if ids[i] == self.end_id:
                return True
            i += 1
        block.read = i
        return False

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.blocks:
            return logits
        for row in [row for row, block in self.blocks.items() if self._closed(block)]:
            del self.blocks[row]
        if not self.blocks:
            return logits
        key = tuple((row, not block.output_ids) for row, block in sorted(self.blocks.items()))
        if key != self._built:
            self._build(key)
        logits.index_put_(self._index, self._neg_inf)
        return logits

    def _build(self, key: Sequence[tuple[int, bool]]) -> None:
        rows: list[int] = []
        cols: list[int] = []
        for row, empty in key:
            ids = [*self.masked_ids, self.end_id] if empty else self.masked_ids
            rows += [row] * len(ids)
            cols += ids
        self._index = (async_tensor_h2d(rows, device=self.device, dtype=torch.int64),
                       async_tensor_h2d(cols, device=self.device, dtype=torch.int64))
        self._built = tuple(key)
