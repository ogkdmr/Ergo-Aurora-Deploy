# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM PR #71117 (vllm/parser/ergo.py, vllm/reasoning/ergo_engine_reasoning_parser.py,
# vllm/tool_parsers/ergo_engine_tool_parser.py), Copyright contributors to the vLLM project.
"""Ergo reasoning and tool-call parser (`--reasoning-parser ergo --tool-call-parser ergo`).

An Ergo assistant turn, after the `<ctrl0><ctrl1>` opening of the prompt::

    ...reasoning...<ctrl2>content<ctrl3>{"name":"f","arguments":{...}}<ctrl4>

Stray CONTROL tokens are dropped, and a `<ctrl1>` in content reopens reasoning.

The server splits the work between two adapters of ErgoParser (vLLM's DelegatingParser): the reasoning adapter
parses until reasoning ends, the tool adapter parses the rest. Both must give what ErgoParser alone gives, with no
control-token text in any field (#20).
"""
import functools
import json
from collections.abc import Sequence

from vllm.parser.engine.adapters import ParserEngineReasoningAdapter, ParserEngineToolAdapter
from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import ParserEngineConfig, ParserState, Transition
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine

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


class _ErgoStreamingEngine(StreamingParserEngine):
    """vLLM's engine, except that `skip_tool_parsing` does not apply while reasoning.

    The reasoning adapter parses with skip_tool_parsing on, so that tool markup in content reaches the tool adapter
    as text. vLLM's engine also keeps it, and the tokens it would drop, as text in reasoning: `<ctrl3>`, `<ctrl4>`,
    and `<ctrl100>` (flushed at the end of a turn that never closed reasoning) ended up in `reasoning` (#20). In
    reasoning nothing is handed on, so the grammar applies as in ErgoParser alone: they are dropped.
    """

    def _on_terminal(self, terminal: str, value: str):
        if not (self.skip_tool_parsing and self.state is ParserState.REASONING):
            return super()._on_terminal(terminal, value)
        self.skip_tool_parsing = False
        try:
            return super()._on_terminal(terminal, value)
        finally:
            self.skip_tool_parsing = True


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
        # vLLM 0.26's ParserEngine has no hook for the engine class (main has `_streaming_engine_cls`). The subclass
        # adds no state, so the engine is retyped in place, as vLLM's get_cached_tokenizer retypes tokenizers.
        self._engine.__class__ = _ErgoStreamingEngine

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

    def reasoning_and_tool_pass_content(self, model_output: str) -> tuple[str | None, str | None]:
        """The non-streaming reasoning pass of the server's DelegatingParser: this grammar's reasoning, and the
        content for the tool pass, which is the content followed by each call as `<ctrl3>{body}<ctrl4>`.

        vLLM's reasoning adapter parses with skip_tool_parsing, which keeps tool markup and dropped tokens as text,
        and the DelegatingParser answers with that text whenever the tool pass finds no call: a stray `<ctrl4>` or
        `<ctrl0>` reached `content` (#20). Here only the calls the tool pass will find again are written back, so
        the content is clean either way. Like the tool pass, this reads text only: the DelegatingParser passes
        neither of them the token ids.
        """
        reasoning, content, info = self._single_pass_parse(model_output, [])
        found = {call.id for call in info.tool_calls}
        calls = "".join(f"{FUNCTION_START}{slot.args}{FUNCTION_END}" for slot in self._tool_slots if slot.id in found)
        return reasoning, (content or "") + calls or None


# Registered as `ergo` reasoning and tool parsers by `register()`. No xgrammar structural tag
# (`structural_tag_model`) is set: forced tool calls via the native format are not ported.
class ErgoParserReasoningAdapter(ParserEngineReasoningAdapter):
    _parser_engine_cls = ErgoParser

    def extract_reasoning(self, model_output, request):
        return self._parser_engine.reasoning_and_tool_pass_content(model_output)


class ErgoParserToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = ErgoParser


# As vLLM's make_adapters does, so the serving layer finds the adapters.
ErgoParser.reasoning_parser_cls = ErgoParserReasoningAdapter
ErgoParser.tool_parser_cls = ErgoParserToolAdapter

