# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM PR #71117 (vllm/parser/ergo.py, vllm/reasoning/ergo_engine_reasoning_parser.py,
# vllm/tool_parsers/ergo_engine_tool_parser.py), Copyright contributors to the vLLM project.
"""Ergo reasoning and tool-call parser (`--reasoning-parser ergo --tool-call-parser ergo`).

An Ergo assistant turn, after the `<ctrl0><ctrl1>` opening of the prompt::

    ...reasoning...<ctrl2>content<ctrl3>{"name":"f","arguments":{...}}<ctrl4>

Stray CONTROL tokens are dropped, and a `<ctrl1>` in content reopens reasoning.
"""
import functools
import json
from collections.abc import Sequence

from vllm.parser.engine.adapters import make_adapters
from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import ParserEngineConfig, ParserState, Transition

from .tokenizer import FUNCTION_END, FUNCTION_START, INTERACTION_START, REASONING_END, REASONING_START


def _ergo_arg_converter(raw_call: str, partial: bool) -> str:
    # The call body is `{"name":...,"arguments":{...}}`. Arguments are sent once complete,
    # re-serialized with JSON's default separators like the reference.
    if partial:
        return ""
    args = json.loads(raw_call).get("arguments")
    return "{}" if args is None else json.dumps(args, ensure_ascii=False)


def _drop(state: ParserState) -> Transition:
    return Transition(state, ())


@functools.cache
def ergo_config() -> ParserEngineConfig:
    reasoning, content, args = ParserState.REASONING, ParserState.CONTENT, ParserState.TOOL_ARGS
    terminals = {"THINK_START": REASONING_START, "THINK_END": REASONING_END,
                 "TOOL_START": FUNCTION_START, "TOOL_END": FUNCTION_END}
    return ParserEngineConfig(
        name="ergo",
        initial_state=reasoning,
        terminals=terminals,
        token_id_terminals=terminals,
        transitions={
            (reasoning, "THINK_END"): Transition(content, (EventType.REASONING_END,)),
            (reasoning, "THINK_START"): _drop(reasoning),
            (reasoning, "TOOL_START"): _drop(reasoning),
            (reasoning, "TOOL_END"): _drop(reasoning),
            (content, "THINK_START"): Transition(reasoning, ()),
            (content, "THINK_END"): _drop(content),
            (content, "TOOL_START"): Transition(args, (EventType.TOOL_CALL_START,)),
            (content, "TOOL_END"): _drop(content),
            (args, "TOOL_END"): Transition(content, (EventType.TOOL_CALL_END,)),
        },
        arg_converter=_ergo_arg_converter,
        stream_arg_deltas=False,
        tool_args_json=True,
        # The reference keeps reasoning and content text as generated.
        strip_trailing_reasoning_whitespace=False,
        drop_whitespace_only_content_before_tools=False,
        strip_content_whitespace_with_tools=False,
    )


class ErgoParser(ParserEngine):
    def __init__(self, tokenizer, tools=None, **kwargs) -> None:
        kwargs.setdefault("parser_engine_config", ergo_config())
        # The server's non-streaming path calls parse() without the prompt, so learn
        # "thinking off" (prompt ends in <ctrl2>: output starts as content) from the
        # request's chat_template_kwargs, as vLLM's gemma4/nemotron_v3 parsers do.
        chat_kwargs = kwargs.get("chat_template_kwargs") or {}
        thinking_off = chat_kwargs.get("enable_thinking", True) is False
        self._prompt_state: ParserState | None = ParserState.CONTENT if thinking_off else None
        super().__init__(tokenizer, tools, **kwargs)

    def adjust_initial_state_from_prompt(self, prompt_token_ids: Sequence[int]) -> None:
        """Start in content when the prompt tail closes reasoning (thinking off or a
        continued final message): the last `<ctrl1>`/`<ctrl2>` of the open turn decides.
        Also applies to a following non-streaming `parse()`."""
        vocab = self.vocab
        decisive = {vocab[REASONING_START]: ParserState.REASONING, vocab[REASONING_END]: ParserState.CONTENT}
        self._prompt_state = None
        for token_id in reversed(prompt_token_ids):
            if token_id in decisive:
                self._prompt_state = decisive[token_id]
                break
            if token_id == vocab[INTERACTION_START]:
                break
        self._reset()
        self._streaming_initialized = True

    def _reset(self, initial_state: ParserState | None = None) -> None:
        state = initial_state if initial_state is not None else self._prompt_state
        super()._reset(state)
        if state == ParserState.CONTENT:
            self._reasoning_ended = True


# Registered as `ergo` reasoning and tool parsers by `register()`. No xgrammar structural tag
# (`structural_tag_model`) is set: forced tool calls via the native format are not ported.
ErgoParserReasoningAdapter, ErgoParserToolAdapter = make_adapters(ErgoParser)

