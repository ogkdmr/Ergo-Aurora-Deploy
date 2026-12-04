# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM PR #71117 (vllm/parser/ergo.py, vllm/reasoning/ergo_engine_reasoning_parser.py,
# vllm/tool_parsers/ergo_engine_tool_parser.py), Copyright contributors to the vLLM project.
"""Ergo reasoning and tool-call parser (`--reasoning-parser ergo --tool-call-parser ergo`).

An Ergo assistant turn, after the `<ctrl0><ctrl1>` opening of the prompt::

    ...reasoning...<ctrl2>content<ctrl3>{"name":"f","arguments":{...}}<ctrl4>

Stray CONTROL tokens are dropped, and a `<ctrl1>` in content reopens reasoning. A turn that never leaves reasoning
(no `<ctrl2>`: the model wrote its answer without closing the reasoning block) and ends with its end token answers
with that text, unless it holds a call's `<ctrl3>`/`<ctrl4>`, the request hides reasoning, or
ERGO_PARSER_PROMOTE_REASONING=0. With ERGO_PARSER_RECOVER=1, a `<ctrl3>` while
reasoning ends reasoning and opens the call, and control tokens inside a call body are dropped (toy-027's `<ctrl2>`
after `"arguments":`).

The server splits the work between two adapters of ErgoParser (vLLM's DelegatingParser): the reasoning adapter
parses until reasoning ends, the tool adapter parses the rest. Both must give what ErgoParser alone gives, with no
control-token text in any field (#20).
"""
import copy
import functools
import json
import os
import weakref
from collections.abc import Sequence

from vllm.entrypoints.openai.engine.protocol import DeltaMessage
from vllm.parser.abstract_parser import DelegatingParser
from vllm.parser.engine.adapters import ParserEngineReasoningAdapter, ParserEngineToolAdapter
from vllm.parser.engine.events import EventType, SemanticEvent
from vllm.parser.engine.incremental_lexer import CONTENT_TERMINAL, IncrementalLexer
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import ParserEngineConfig, ParserState, Transition
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine
from vllm.parser.engine.token_id_scanner import PreLexedTerminal, TokenIDScanner

from .tokenizer import (FUNCTION_END, FUNCTION_START, INTERACTION_END, INTERACTION_START, REASONING_END,
                        REASONING_START)


def _ergo_arg_converter(raw_call: str, partial: bool) -> str:
    # The call body is `{"name":...,"arguments":{...}}`. Arguments are sent once complete,
    # re-serialized with JSON's default separators like the reference. A body that is JSON
    # but not an object raises ValueError, which the engine handles as it does invalid JSON
    # (an AttributeError from `.get` escaped it and failed the whole request).
    if partial:
        return ""
    call = json.loads(raw_call)
    if not isinstance(call, dict):
        raise ValueError(f"an Ergo call body is a JSON object, not {type(call).__name__}")
    args = call.get("arguments")
    return "{}" if args is None else json.dumps(args, ensure_ascii=False)


def _joined(first: DeltaMessage | None, second: DeltaMessage | None) -> DeltaMessage | None:
    """One delta holding `first` then `second`. Only non-empty fields are set, as vLLM builds deltas: the server
    dumps them with exclude_unset."""
    if first is None or second is None:
        return first or second
    fields = {"content": (first.content or "") + (second.content or ""),
              "reasoning": (first.reasoning or "") + (second.reasoning or ""),
              "tool_calls": (first.tool_calls or []) + (second.tool_calls or [])}
    return DeltaMessage(**{name: value for name, value in fields.items() if value})


def _drop(state: ParserState) -> Transition:
    return Transition(state, ())


@functools.cache
def ergo_config(recover: bool = False) -> ParserEngineConfig:
    reasoning, content, args = ParserState.REASONING, ParserState.CONTENT, ParserState.TOOL_ARGS
    terminals = {"THINK_START": REASONING_START, "THINK_END": REASONING_END,
                 "TOOL_START": FUNCTION_START, "TOOL_END": FUNCTION_END}
    transitions = {
        (reasoning, "THINK_END"): Transition(content, (EventType.REASONING_END,)),
        (reasoning, "THINK_START"): _drop(reasoning),
        (reasoning, "TOOL_START"): _drop(reasoning),
        (reasoning, "TOOL_END"): _drop(reasoning),
        (content, "THINK_START"): Transition(reasoning, ()),
        (content, "THINK_END"): _drop(content),
        (content, "TOOL_START"): Transition(args, (EventType.TOOL_CALL_START,)),
        (content, "TOOL_END"): _drop(content),
        (args, "TOOL_END"): Transition(content, (EventType.TOOL_CALL_END,)),
    }
    if recover:   # ERGO_PARSER_RECOVER=1, for job 9159761's toy-027: <ctrl3>{"name":"Bash","arguments":<ctrl2>{...}}<ctrl4>
        transitions[(reasoning, "TOOL_START")] = Transition(args, (EventType.REASONING_END, EventType.TOOL_CALL_START))
        for terminal in ("THINK_START", "THINK_END", "TOOL_START"):
            transitions[(args, terminal)] = _drop(args)   # was text in the arguments
    return ParserEngineConfig(
        name="ergo",
        initial_state=reasoning,
        terminals=terminals,
        token_id_terminals=terminals,
        transitions=transitions,
        arg_converter=_ergo_arg_converter,
        stream_arg_deltas=False,
        tool_args_json=True,
        # The reference keeps reasoning and content text as generated.
        strip_trailing_reasoning_whitespace=False,
        drop_whitespace_only_content_before_tools=False,
        strip_content_whitespace_with_tools=False,
    )


class _ErgoStreamingEngine(StreamingParserEngine):
    """vLLM's engine, plus the hand-off of the server's streaming reasoning pass.

    With `hand_off` set, the engine parses with the whole grammar while reasoning, and once reasoning has ended it
    passes the rest of the delta through as raw text. The DelegatingParser gives that text, with the delta's token
    ids from the same point (`ErgoParser.extract_content_ids`), to the tool adapter, which parses the rest of the
    turn. vLLM's reasoning pass instead parsed on in skip_tool_parsing mode. That mode keeps tool markup and dropped
    tokens as text, in reasoning too, where they leaked. It also consumes a `<ctrl1>` that reopens reasoning in the
    same merged delta, after which the text handed on no longer matched its ids and the rest of the stream was
    misplaced (#20).
    """

    hand_off = False

    @classmethod
    def for_parser(cls, config: ParserEngineConfig, tokenizer) -> "_ErgoStreamingEngine":
        """A fresh engine sharing the tables vLLM derives from `config` and `tokenizer`, which are built once per
        tokenizer. Both are immutable, and building the drop table from the tokenizer's 105 special tokens made half
        the cost of an engine: there are two per parser, three parsers per streamed chat request (#20)."""
        built = _ENGINES.setdefault(tokenizer, {})
        if (entry := built.get(id(config))) is None or entry[0] is not config:
            entry = built[id(config)] = (config, cls(config, tokenizer, vocab=tokenizer.get_vocab()))
        engine = copy.copy(entry[1])   # shares config, the token-id and drop tables, the lexer shape
        engine._scanner = TokenIDScanner(engine._resolved_token_ids, tokenizer)
        engine._lexer = IncrementalLexer(engine._lexer._shape, content_terminal=CONTENT_TERMINAL)
        engine.reset()
        return engine

    def reset(self, initial_state: ParserState | None = None) -> None:
        super().reset(initial_state=initial_state)
        self.hand_off = False
        # Until a transition leaves reasoning, or call markup turns up in it: a call written while reasoning is not an
        # answer, and promoting it would put the call's JSON in the answer, as toy-027's leaked call did.
        self.reasoning_only = self.state is ParserState.REASONING

    def _on_terminal(self, terminal: str, value: str):
        if self.state is ParserState.REASONING and terminal in ("TOOL_START", "TOOL_END"):
            self.reasoning_only = False
        return super()._on_terminal(terminal, value)

    def _apply_transition(self, transition: Transition, value: str):
        if transition.next_state is not ParserState.REASONING:
            self.reasoning_only = False
        return super()._apply_transition(transition, value)

    def _process_scanner_items(self, items):
        if not self.hand_off:
            return super()._process_scanner_items(items)
        events: list[SemanticEvent] = []
        for i, item in enumerate(items):
            if self.state is ParserState.REASONING and self._opens_call(item):
                # ERGO_PARSER_RECOVER: this <ctrl3> ends reasoning, and the call is the tool adapter's to parse.
                events.extend(self._process_lex_tokens(self._lexer.flush()))
                events.append(SemanticEvent(EventType.REASONING_END, tool_index=self.tool_index))
                self.state, self.reasoning_only = ParserState.CONTENT, False
            if self.state is not ParserState.REASONING:   # the rest is the tool adapter's
                if text := "".join(rest.text for rest in items[i:]):
                    events.append(SemanticEvent(EventType.TEXT_CHUNK, value=text, tool_index=self.tool_index))
                break
            events.extend(super()._process_scanner_items([item]))
        return events

    def _opens_call(self, item) -> bool:
        if not isinstance(item, PreLexedTerminal):
            return False
        transition = self.config.transitions.get((ParserState.REASONING, item.terminal))
        return transition is not None and transition.next_state in self._TOOL_STATES


# tokenizer -> {id(config): (config, prototype engine)}
_ENGINES: "weakref.WeakKeyDictionary[object, dict[int, tuple[ParserEngineConfig, _ErgoStreamingEngine]]]" = \
    weakref.WeakKeyDictionary()


class _WithoutSpecialTokens:
    """The tokenizer as vLLM 0.26's ParserEngine.__init__ sees it from ErgoParser: without special tokens, so the
    engine it always builds (main lets a parser choose, `_streaming_engine_cls`) skips the drop table. ErgoParser
    replaces that engine right away."""

    def __init__(self, tokenizer) -> None:
        self._tokenizer = tokenizer

    @property
    def all_special_tokens(self):
        raise NotImplementedError   # vLLM's _build_drop_info then builds no drop table

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)


class ErgoParser(ParserEngine):
    def __init__(self, tokenizer, tools=None, **kwargs) -> None:
        self._recover = os.environ.get("ERGO_PARSER_RECOVER", "0") == "1"
        kwargs.setdefault("parser_engine_config", ergo_config(self._recover))
        # The server's non-streaming path calls parse() without the prompt, so learn
        # "thinking off" (prompt ends in <ctrl2>: output starts as content) from the
        # request's chat_template_kwargs, as vLLM's gemma4/nemotron_v3 parsers do.
        chat_kwargs = kwargs.get("chat_template_kwargs") or {}
        thinking_off = chat_kwargs.get("enable_thinking", True) is False
        self._prompt_state: ParserState | None = ParserState.CONTENT if thinking_off else None
        self._promote = os.environ.get("ERGO_PARSER_PROMOTE_REASONING", "1") == "1"
        self._reasoning_text: list[str] = []   # streamed so far, while reasoning_only (for the promotion)
        self._single_pass = False
        self._ended_by_stop: bool | None = None   # whether the last token seen is the end of the turn; None: no ids
        self._shows_reasoning = True              # the request's include_reasoning, once a request is seen
        super().__init__(_WithoutSpecialTokens(tokenizer), tools, **kwargs)
        self.model_tokenizer = tokenizer
        self._engine = _ErgoStreamingEngine.for_parser(self.parser_engine_config, tokenizer)
        self._end_of_turn = frozenset({self.vocab[INTERACTION_END], tokenizer.eos_token_id})
        # A pass without token ids can't tell a control token from text that only looks like one, so it keeps
        # ERGO_PARSER_RECOVER's rules out: they would drop text, e.g. a "<ctrl2>" the model typed in an argument.
        self._text_engine = (_ErgoStreamingEngine.for_parser(ergo_config(), tokenizer) if self._recover
                             else self._engine)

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
        self._reasoning_text = []
        self._ended_by_stop = None

    def _feed(self, delta_text, delta_token_ids):
        if delta_token_ids:
            self._ended_by_stop = delta_token_ids[-1] in self._end_of_turn
        return super()._feed(delta_text, delta_token_ids)

    def _check_skip_tool_parsing(self, request) -> None:
        self._note_request(request)
        super()._check_skip_tool_parsing(request)

    def _note_request(self, request) -> None:
        self._shows_reasoning = getattr(request, "include_reasoning", True) is not False

    def _extract_name_and_args(self, raw_body: str) -> tuple[str, str]:
        """vLLM's, with a name that is not a string taken for no name: the call is then no call, like a body that is
        not JSON. vLLM built a FunctionCall from it, which raised and failed the request (#27 review)."""
        name, args = super()._extract_name_and_args(raw_body)
        return (name if isinstance(name, str) else ""), args

    def get_streaming_fallback_content(self, text, request):
        """None. The DelegatingParser calls this, with the request, just before the reasoning adapter's
        finish_streaming, which promotes: the streaming reasoning pass sees no request otherwise."""
        self._note_request(request)
        return None

    def _promotes(self) -> bool:
        """Whether a turn that never left reasoning answers with its reasoning. Only if it ended with its end token
        (a thought cut by max_tokens is no answer), and only if the request shows reasoning (include_reasoning false
        hides it; its copy as the answer would show it)."""
        return self._promote and self._engine.reasoning_only and self._shows_reasoning and self._ended_by_stop is True

    def extract_reasoning_streaming(self, previous_text, current_text, delta_text, previous_token_ids,
                                    current_token_ids, delta_token_ids):
        """The streaming reasoning pass of the server's DelegatingParser: reasoning, then the raw rest of the delta in
        which it ends, for the tool pass (see _ErgoStreamingEngine)."""
        self.initialize_streaming()
        self._engine.hand_off = True
        return super().extract_reasoning_streaming(previous_text, current_text, delta_text, previous_token_ids,
                                                   current_token_ids, delta_token_ids)

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        """The ids after the first `<ctrl2>`, where the streaming reasoning pass hands the turn on (with
        ERGO_PARSER_RECOVER, from a `<ctrl3>` before it on). vLLM's default takes them after the last `<ctrl2>`,
        which drops whatever a `<ctrl1>` reopened in between."""
        end = self._reasoning_end_token_id
        call = self.vocab[FUNCTION_START] if self._recover else None
        for i, token_id in enumerate(input_ids):
            if token_id == end:
                return input_ids[i + 1:]
            if token_id == call:
                return input_ids[i:]
        return input_ids

    _TOOL_EVENTS = frozenset({EventType.TOOL_CALL_START, EventType.TOOL_NAME, EventType.ARG_VALUE_CHUNK,
                              EventType.TOOL_CALL_END})

    def _events_to_delta(self, events, finished: bool = False) -> DeltaMessage | None:
        """vLLM's conversion, with the text after a call kept in order and kept at all.

        vLLM holds back text that follows a call in the same delta, to send it after the call. When it sends it in
        that same delta (the call gave no tool-call delta), it puts it before the delta's earlier text; main fixed
        that (carried_deferred / deferred_now). It also never sends it once the last delta is done, so it was lost
        from a merged final delta and from every non-streaming parse (#20). Here the text before the delta's first
        call goes through on its own, and whatever is still held back when the turn ends is sent.
        """
        first_call = next((i for i, e in enumerate(events) if e.type in self._TOOL_EVENTS), 0)
        if first_call and not self._suppress_tool_calls:
            delta = _joined(super()._events_to_delta(events[:first_call], finished=finished),
                            super()._events_to_delta(events[first_call:], finished=finished))
        else:
            delta = super()._events_to_delta(events, finished=finished)
        if finished and self._deferred_content:
            delta = _joined(delta, DeltaMessage(content=self._deferred_content))
            self._deferred_content = ""
        if self._promote and self._engine.reasoning_only and not self._single_pass:
            if delta is not None and delta.reasoning:
                self._reasoning_text.append(delta.reasoning)
            if finished and self._reasoning_text and self._promotes():
                # The stream already sent this text as reasoning, which can't be taken back: it is sent again as
                # the answer, as vLLM's NemotronV3 parser does (force_nonempty_content). Holding reasoning back
                # until the turn shows whether it closes would leave a long-thinking stream silent for minutes.
                delta = _joined(delta, DeltaMessage(content="".join(self._reasoning_text)))
            if finished:
                self._reasoning_text = []
        return delta

    def _single_pass_parse(self, text, token_ids, initial_state: ParserState | None = None):
        """vLLM's single pass, with the recovery's rules only if there are token ids; a turn that never left
        reasoning answers with its reasoning, which is then empty."""
        engine, self._single_pass = self._engine, True
        if not token_ids:
            self._engine = self._text_engine
        try:
            reasoning, content, info = super()._single_pass_parse(text, token_ids, initial_state=initial_state)
            promote = bool(reasoning) and self._promotes()
        finally:
            self._engine, self._single_pass = engine, False
        return (None, reasoning, info) if promote else (reasoning, content, info)

    def reasoning_and_tool_pass_content(self, model_output: str, request=None,
                                        token_ids: Sequence[int] = ()) -> tuple[str | None, str | None]:
        """The non-streaming reasoning pass of the server's DelegatingParser: this grammar's reasoning, and the
        content for the tool pass, which is the content followed by each call as `<ctrl3>{body}<ctrl4>`.

        vLLM's reasoning adapter parses with skip_tool_parsing, which keeps tool markup and dropped tokens as text,
        and the DelegatingParser answers with that text whenever the tool pass finds no call: a stray `<ctrl4>` or
        `<ctrl0>` reached `content` (#20). Here only the calls the tool pass will find again are written back, so
        the content is clean either way. It reads the output's token ids, which ErgoDelegatingParser hands it; the
        tool pass reads text only.
        """
        if request is not None:   # its tools, and tool_choice none, which leaves calls out (#27 review)
            self._check_skip_tool_parsing(request)
        reasoning, content, info = self._single_pass_parse(model_output, token_ids)
        found = {call.id for call in info.tool_calls}
        calls = "".join(f"{FUNCTION_START}{slot.args}{FUNCTION_END}" for slot in self._tool_slots if slot.id in found)
        return reasoning, (content or "") + calls or None


# Registered as `ergo` reasoning and tool parsers by `register()`. No xgrammar structural tag
# (`structural_tag_model`) is set: forced tool calls via the native format are not ported.
class ErgoParserReasoningAdapter(ParserEngineReasoningAdapter):
    """vLLM's adapter, without skip_tool_parsing: non-streaming it hands the tool pass only the calls the whole grammar
    found, streaming the raw rest of the turn (see ErgoParser)."""

    _parser_engine_cls = ErgoParser
    output_token_ids: Sequence[int] = ()   # for the next extract_reasoning, set by ErgoDelegatingParser.parse

    def extract_reasoning(self, model_output, request):
        ids, self.output_token_ids = self.output_token_ids, ()
        return self._parser_engine.reasoning_and_tool_pass_content(model_output, request, ids)

    def extract_reasoning_streaming(self, previous_text, current_text, delta_text, previous_token_ids,
                                    current_token_ids, delta_token_ids):
        return self._parser_engine.extract_reasoning_streaming(previous_text, current_text, delta_text,
                                                               previous_token_ids, current_token_ids, delta_token_ids)

    def finish_streaming(self) -> DeltaMessage | None:
        return self._parser_engine.finish_streaming()


class ErgoParserToolAdapter(ParserEngineToolAdapter):
    """vLLM's adapter, except for the reasoning of its first delta, which goes out with its next one.

    In the delta where reasoning ends, vLLM's DelegatingParser keeps one pass's reasoning only: the reasoning pass's,
    unless this pass has some too (a `<ctrl1>` after the `<ctrl2>` in the same merged delta), which then replaces it
    and the reasoning pass's text is lost. This pass's own reasoning can wait a delta; at the end of the stream,
    finish_streaming sends it.
    """

    _parser_engine_cls = ErgoParser

    def __init__(self, tokenizer, tools=None, **kwargs) -> None:
        super().__init__(tokenizer, tools, **kwargs)
        self._held_reasoning = ""

    def extract_tool_calls_streaming(self, previous_text, current_text, delta_text, previous_token_ids,
                                     current_token_ids, delta_token_ids, request) -> DeltaMessage | None:
        first = not self._parser_engine._streaming_initialized
        delta = self._release(super().extract_tool_calls_streaming(
            previous_text, current_text, delta_text, previous_token_ids, current_token_ids, delta_token_ids, request))
        if first and delta is not None and delta.reasoning:
            self._held_reasoning = delta.reasoning
            delta = _joined(DeltaMessage(content=delta.content) if delta.content else None,
                            DeltaMessage(tool_calls=delta.tool_calls) if delta.tool_calls else None)
        return delta

    def finish_streaming(self) -> DeltaMessage | None:
        return self._release(super().finish_streaming())

    def _release(self, delta: DeltaMessage | None) -> DeltaMessage | None:
        if not self._held_reasoning:
            return delta
        held, self._held_reasoning = self._held_reasoning, ""
        if delta is None:
            return DeltaMessage(reasoning=held)
        delta.reasoning = held + (delta.reasoning or "")
        return delta


# As vLLM's make_adapters does, so the serving layer finds the adapters.
ErgoParser.reasoning_parser_cls = ErgoParserReasoningAdapter
ErgoParser.tool_parser_cls = ErgoParserToolAdapter


class ErgoDelegatingParser(DelegatingParser):
    """The parser the server builds for `--reasoning-parser ergo`: vLLM's DelegatingParser over the `ergo` adapters,
    whose parse() also hands the reasoning adapter the output's token ids.

    vLLM 0.26's DelegatingParser.parse gets them from the serving code and drops them (main's does too), so the
    non-streaming pass read text alone. It couldn't tell a turn that ended from one cut by max_tokens, nor a
    control token from text that only looks like one (#20). Upstream composes model-specific parsers in
    ParserManager (KimiK3Parser, CohereCommandParser); 0.26 has no hook for that, so register() wraps get_parser
    (ergo_parser_class).
    """

    def parse(self, model_output, request, enable_auto_tools=False, model_output_token_ids=()):
        if isinstance(self._reasoning_parser, ErgoParserReasoningAdapter):
            self._reasoning_parser.output_token_ids = list(model_output_token_ids)
        return super().parse(model_output, request, enable_auto_tools, model_output_token_ids)


@functools.cache
def _ergo_delegating(reasoning_cls, tool_cls) -> type[ErgoDelegatingParser]:
    return type("ErgoDelegatingParser", (ErgoDelegatingParser,),
                {"reasoning_parser_cls": reasoning_cls, "tool_parser_cls": tool_cls})


def ergo_parser_class(parser_cls):
    """What ParserManager.get_parser returns with the plugin: the class vLLM composed, or ErgoDelegatingParser over the
    same adapters when it is a DelegatingParser with the `ergo` reasoning adapter."""
    if (parser_cls is None or not issubclass(parser_cls, DelegatingParser)
            or issubclass(parser_cls, ErgoDelegatingParser)
            or parser_cls.reasoning_parser_cls is not ErgoParserReasoningAdapter):
        return parser_cls
    return _ergo_delegating(parser_cls.reasoning_parser_cls, parser_cls.tool_parser_cls)

