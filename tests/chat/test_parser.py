"""Reasoning and tool-call parsing (ported from vLLM PR #71117 tests/parser/engine/test_ergo.py;
the xgrammar structural-tag tests are not ported, see README)."""
import json

import pytest

pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
from conftest import ids_of

from vllm_ergo_xpu.parser import ErgoParser

TOOLS = [{"type": "function", "function": {
    "name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}}]


@pytest.fixture(scope="module", autouse=True)
def _register():
    import vllm_ergo_xpu

    vllm_ergo_xpu.register()


def _request(**kwargs):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    return ChatCompletionRequest.model_validate(
        {"model": "ergo", "messages": [{"role": "user", "content": "hi"}], **kwargs})


def _stream(parser, tokenizer, ids, request, prompt_token_ids=None):
    """Feed one token per delta, as the server does; collect the deltas."""
    reasoning, content = "", ""
    calls: dict[int, dict[str, str]] = {}
    for i, token_id in enumerate(ids):
        delta = parser.parse_delta(tokenizer.decode([token_id]), [token_id], request, prompt_token_ids,
                                   finished=i == len(ids) - 1)
        if delta is None:
            continue
        reasoning += delta.reasoning or ""
        content += delta.content or ""
        for call in delta.tool_calls or []:
            entry = calls.setdefault(call.index, {"name": "", "arguments": ""})
            entry["name"] += call.function.name or ""
            entry["arguments"] += call.function.arguments or ""
    return reasoning, content, list(calls.values())


def _parse(parser, tokenizer, ids, request):
    reasoning, content, tool_calls = parser.parse(tokenizer.decode(ids), request, enable_auto_tools=True,
                                                  model_output_token_ids=ids)
    return reasoning, content, [{"name": c.name, "arguments": c.arguments} for c in tool_calls or []]


def _registered_parser(tokenizer, request, chat_template_kwargs=None):
    """What `--reasoning-parser ergo --tool-call-parser ergo --enable-auto-tool-choice` builds,
    constructed the way vLLM's chat-completions server does (with the request's
    chat_template_kwargs)."""
    from vllm.parser.parser_manager import ParserManager

    cls = ParserManager.get_parser(tool_parser_name="ergo", reasoning_parser_name="ergo", enable_auto_tools=True)
    parser = cls(tokenizer, request.tools, chat_template_kwargs=chat_template_kwargs or {})
    parser.adjust_request(request)
    assert request.skip_special_tokens is False  # CONTROL pieces must reach the parser
    return parser


@pytest.mark.parametrize("streaming", [False, True])
def test_reasoning_content_and_tool_call(tiny, streaming):
    ids = ids_of(tiny, "the quick", 2, "now", 3, '{"name":"f","arguments":{"x":1}}', 4)
    request = _request(tools=TOOLS)
    parser = ErgoParser(tiny, request.tools)
    reasoning, content, calls = (_stream(parser, tiny, ids, request) if streaming
                                 else _parse(parser, tiny, ids, request))
    assert reasoning == "the quick"
    assert content == "now"
    # Arguments are re-serialized with JSON's default separators.
    assert calls == [{"name": "f", "arguments": json.dumps({"x": 1})}]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(("prompt_tail", "expected"), [((1,), ("brown", "")), ((1, 2), ("", "brown"))])
def test_prompt_tail_picks_reasoning_or_content(tiny, streaming, prompt_tail, expected, monkeypatch):
    """Output after an open `<ctrl1>` is reasoning; after a closed `<ctrl2>` (thinking off or a
    continued final message), it is content. (Without the promotion of a turn that never leaves
    reasoning, test_a_turn_that_never_leaves_reasoning_answers_with_it.)"""
    monkeypatch.setenv("ERGO_PARSER_PROMOTE_REASONING", "0")
    prompt = ids_of(tiny, "User", 0, "hi", 100, "\nAssistant", 0, *prompt_tail)
    ids = ids_of(tiny, "brown")
    request = _request()
    parser = ErgoParser(tiny, None)
    if streaming:
        reasoning, content, _ = _stream(parser, tiny, ids, request, prompt)
    else:
        parser.adjust_initial_state_from_prompt(prompt)
        reasoning, content, _ = _parse(parser, tiny, ids, request)
    assert (reasoning or "", content or "") == expected


def test_reasoning_end_detection_matches_extraction(tiny):
    parser = ErgoParser(tiny, None)
    assert not parser.is_reasoning_end(ids_of(tiny, 0, 1, "brown"))
    assert parser.is_reasoning_end(ids_of(tiny, 0, 1, "brown", 2))


# ---- the registered `ergo` parsers, through vLLM's ParserManager, on the real tokenizer ----

CALLS = [{"name": "get_weather", "arguments": {"city": "Paris"}},
         {"name": "get_weather", "arguments": {"city": "Zürich", "days": [1, 2]}}]
WEATHER = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "array"}}}}}]


def _output(tokenizer):
    parts = ["I should call the tool twice.\n", 2, "Checking both.\n"]
    for call in CALLS:
        parts += [3, json.dumps(call, ensure_ascii=False, separators=(",", ":")), 4]
    return ids_of(tokenizer, *parts, 100)


@pytest.mark.parametrize("streaming", [False, True])
def test_registered_parsers_split_reasoning_content_and_calls(ergo, streaming):
    request = _request(tools=WEATHER)
    parser = _registered_parser(ergo, request)
    ids = _output(ergo)
    if streaming:
        prompt = ids_of(ergo, "\nAssistant", 0, 1)
        reasoning, content, calls = _stream(parser, ergo, ids, request, prompt)
    else:
        reasoning, content, calls = _parse(parser, ergo, ids, request)
    assert reasoning == "I should call the tool twice.\n"
    assert content == "Checking both.\n"
    assert [{"name": c["name"], "arguments": json.loads(c["arguments"])} for c in calls] == CALLS


@pytest.mark.parametrize("streaming", [False, True])
def test_registered_parsers_thinking_off(ergo, streaming):
    """With `enable_thinking=False` the prompt ends in `<ctrl2>`: everything is content.
    Non-streaming `parse()` never sees the prompt in the server, so the parser must learn
    it from chat_template_kwargs (regression: job 9158521 returned content=None)."""
    request = _request()
    parser = _registered_parser(ergo, request, {"enable_thinking": False})
    ids = ids_of(ergo, "126", 100)
    prompt = ids_of(ergo, "\nAssistant", 0, 1, 2)
    if streaming:
        reasoning, content, calls = _stream(parser, ergo, ids, request, prompt)
    else:
        reasoning, content, calls = _parse(parser, ergo, ids, request)
    assert (reasoning or "", content, calls) == ("", "126", [])


def test_text_lookalikes_are_not_control_tokens(ergo):
    """A model writing the text "<ctrl3>" (not the CONTROL id) is plain content."""
    request = _request(tools=WEATHER)
    parser = _registered_parser(ergo, request)
    ids = ids_of(ergo, "r", 2, 'see <ctrl3>{"name":"get_weather","arguments":{}}<ctrl4>', 100)
    reasoning, content, calls = _stream(parser, ergo, ids, request, ids_of(ergo, "\nAssistant", 0, 1))
    assert (reasoning, calls) == ("r", [])
    assert content == 'see <ctrl3>{"name":"get_weather","arguments":{}}<ctrl4>'


@pytest.mark.parametrize(("parts", "content"), [
    (["r", 2, "x", 3, "no name here", 4, 100], "x"),   # a call body the tool pass can't take
    (["r", 2, "a", 0, "b", 4, 100], "ab"),             # stray <ctrl0> and <ctrl4>
    (["r", 3, '{"name":"get_weather","arguments":{}}', 4, 2, "y", 100], "y"),   # call markup in reasoning
])
def test_registered_parsers_never_answer_with_control_token_text(ergo, parts, content):
    """Non-streaming, the DelegatingParser answers with the reasoning pass's content when the tool pass finds no
    call. That content used to keep the markup and stray control tokens as text (#20)."""
    request = _request(tools=WEATHER)
    reasoning, got, calls = _parse(_registered_parser(ergo, request), ergo, ids_of(ergo, *parts), request)
    assert (got, calls) == (content, []) and "<ctrl" not in reasoning


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("body", ['""', "[1, 2]", '[{"name":"get_weather","arguments":{}}]', "null"])
def test_a_call_body_that_is_json_but_not_an_object_is_no_crash(ergo, streaming, body):
    """`.get` on such a body raised an AttributeError that vLLM's engine doesn't catch, failing the request."""
    request = _request(tools=WEATHER)
    parser = _registered_parser(ergo, request)
    ids = ids_of(ergo, "r", 2, "ok", 3, body, 4, 100)
    if streaming:
        reasoning, content, calls = _stream(parser, ergo, ids, request, ids_of(ergo, "\nAssistant", 0, 1))
    else:
        reasoning, content, calls = _parse(parser, ergo, ids, request)
    assert (reasoning, content) == ("r", "ok")
    assert all(not call["arguments"] or not call["arguments"].startswith("{") for call in calls)


def test_parser_engines_share_the_tokenizer_tables_and_nothing_else(ergo):
    """ErgoParser builds the tables vLLM derives from the tokenizer (token-id terminals, the drop table of its
    special tokens) once per tokenizer and config, and gives each parser a copy with its own scanner and lexer (#20).
    Its engine has the attributes of one vLLM builds itself, so vLLM state the copy would share can't slip in."""
    from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine

    from vllm_ergo_xpu.parser import ErgoParser, ergo_config

    a, b = ErgoParser(ergo, None)._engine, ErgoParser(ergo, None)._engine
    assert a._resolved_token_ids is b._resolved_token_ids and a._lexer._shape is b._lexer._shape
    assert a._scanner is not b._scanner and a._lexer is not b._lexer
    vllm_engine = StreamingParserEngine(ergo_config(), ergo)
    assert set(vars(a)) == set(vars(vllm_engine)) | {"hand_off", "reasoning_only"}
    assert a._resolved_token_ids == vllm_engine._resolved_token_ids and a._has_drops


def test_parsers_on_one_tokenizer_stream_independently(ergo):
    """Two requests' parsers, fed delta by delta in turn, each parse their own output."""
    request = _request(tools=WEATHER)
    outputs = [_output(ergo), ids_of(ergo, "r", 2, "a", 0, "b", 1, "more", 2, "c", 100)]
    alone = [_stream(_registered_parser(ergo, request), ergo, ids, request, ids_of(ergo, "\nAssistant", 0, 1))
             for ids in outputs]
    parsers = [_registered_parser(ergo, request) for _ in outputs]
    got = [["", "", {}] for _ in outputs]
    prompt = ids_of(ergo, "\nAssistant", 0, 1)
    for step in range(max(map(len, outputs))):
        for parser, ids, acc in zip(parsers, outputs, got):
            if step >= len(ids):
                continue
            delta = parser.parse_delta(ergo.decode([ids[step]]), [ids[step]], request, prompt,
                                       finished=step == len(ids) - 1)
            if delta is None:
                continue
            acc[0] += delta.reasoning or ""
            acc[1] += delta.content or ""
            for call in delta.tool_calls or []:
                entry = acc[2].setdefault(call.index, {"name": "", "arguments": ""})
                entry["name"] += call.function.name or ""
                entry["arguments"] += call.function.arguments or ""
    assert [(r, c, list(calls.values())) for r, c, calls in got] == alone
    assert alone[1] == ("rmore", "abc", [])


@pytest.mark.parametrize("promote", ["1", "0"], ids=["default", "promotion_off"])
def test_a_turn_that_never_leaves_reasoning_answers_with_it(ergo, promote, monkeypatch):
    """Codex's "no last agent message" (#20, job 9160006: 5 of 356 answer turns): the model wrote its answer without
    the empty reasoning block, `{...}<ctrl100>`, all of it reasoning. By default that text is the answer: moved there
    non-streaming (as /v1/responses' response.completed is built), sent again as content at the end of a stream
    (its reasoning deltas are out already). ERGO_PARSER_PROMOTE_REASONING=0 keeps it reasoning only."""
    monkeypatch.setenv("ERGO_PARSER_PROMOTE_REASONING", promote)
    answer = '{"id":"toy-009","word":"aurora","reversed":"arorua","length":6}'
    ids, prompt = ids_of(ergo, answer, 100), ids_of(ergo, "\nAssistant", 0, 1)
    request = _request(tools=WEATHER)
    streamed = _stream(_registered_parser(ergo, request), ergo, ids, request, prompt)
    full = _parse(_registered_parser(ergo, request), ergo, ids, request)
    alone = _parse(ErgoParser(ergo, request.tools), ergo, ids, request)
    if promote == "1":
        assert streamed == (answer, answer, []) and full == alone == (None, answer, [])
    else:
        assert streamed == (answer, "", []) and full == alone == (answer, None, [])


@pytest.mark.parametrize("markup", [(3, 4), (4,)], ids=["call", "stray_ctrl4"])
def test_a_call_written_while_reasoning_is_not_promoted(ergo, markup):
    """Promoting it would make the call's JSON the answer, as toy-027's leaked call did; it stays reasoning
    (ERGO_PARSER_RECOVER parses it as the call)."""
    call = '{"name":"get_weather","arguments":{"city":"Paris"}}'
    parts = ["Let me check.", *([3] if 3 in markup else []), call, 4, 100]
    ids, prompt = ids_of(ergo, *parts), ids_of(ergo, "\nAssistant", 0, 1)
    request = _request(tools=WEATHER)
    assert _stream(_registered_parser(ergo, request), ergo, ids, request, prompt) == ("Let me check." + call, "", [])
    assert _parse(_registered_parser(ergo, request), ergo, ids, request) == ("Let me check." + call, None, [])


@pytest.mark.parametrize("streaming", [False, True])
def test_recovery_drops_control_tokens_inside_a_call_body(ergo, streaming, monkeypatch):
    """With ERGO_PARSER_RECOVER=1, as toy-027's <ctrl2> after `"arguments":`. Off by default, where such a token is
    argument text, and the body is not JSON."""
    monkeypatch.setenv("ERGO_PARSER_RECOVER", "1")
    request = _request(tools=WEATHER)
    ids = ids_of(ergo, "r", 2, "ok", 3, '{"name":"get_weather",', 1, '"arguments":', 2, '{"city":"Paris"}}', 4, 100)
    parser = _registered_parser(ergo, request)
    got = (_stream(parser, ergo, ids, request, ids_of(ergo, "\nAssistant", 0, 1)) if streaming
           else _parse(parser, ergo, ids, request))
    assert got == ("r", "ok", [{"name": "get_weather", "arguments": json.dumps({"city": "Paris"})}])


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("case", ["include_reasoning_false", "cut_by_max_tokens"])
def test_only_a_finished_turn_with_reasoning_shown_is_promoted(ergo, streaming, case):
    """Review of #27. A thought cut by max_tokens is not an answer, and a request with include_reasoning false must
    not get its reasoning back as the answer. Non-streaming, ErgoDelegatingParser hands the reasoning pass the token
    ids that tell whether the turn ended with <ctrl100>."""
    request = _request(tools=WEATHER, include_reasoning=case != "include_reasoning_false")
    ids = ids_of(ergo, "the answer", *([100] if case == "include_reasoning_false" else []))
    prompt = ids_of(ergo, "\nAssistant", 0, 1)
    for parser in (_registered_parser(ergo, request), ErgoParser(ergo, request.tools)):
        _, content, calls = (_stream(parser, ergo, ids, request, prompt) if streaming
                             else _parse(parser, ergo, ids, request))
        assert not content and not calls, type(parser).__name__


def test_the_server_parses_ergo_with_its_own_composition():
    """`--reasoning-parser ergo` gets ErgoDelegatingParser, over the same adapters; other parsers are vLLM's."""
    from vllm.parser.parser_manager import ParserManager

    from vllm_ergo_xpu.parser import ErgoDelegatingParser, ErgoParserReasoningAdapter, ErgoParserToolAdapter

    both = ParserManager.get_parser(tool_parser_name="ergo", reasoning_parser_name="ergo", enable_auto_tools=True)
    alone = ParserManager.get_parser(reasoning_parser_name="ergo")
    assert issubclass(both, ErgoDelegatingParser) and issubclass(alone, ErgoDelegatingParser)
    assert (both.reasoning_parser_cls, both.tool_parser_cls) == (ErgoParserReasoningAdapter, ErgoParserToolAdapter)
    assert alone.tool_parser_cls is None
    assert not issubclass(ParserManager.get_parser(tool_parser_name="ergo", enable_auto_tools=True),
                          ErgoDelegatingParser)


@pytest.mark.parametrize("streaming", [False, True])
def test_recovery_keeps_text_that_only_looks_like_a_control_token(ergo, streaming, monkeypatch):
    """Review of #27. ERGO_PARSER_RECOVER drops control tokens inside a call body, but a "<ctrl2>" the model typed
    in an argument is text. Streaming kept it; the tool pass, which parses text only, dropped it."""
    monkeypatch.setenv("ERGO_PARSER_RECOVER", "1")
    request = _request(tools=WEATHER)
    ids = ids_of(ergo, "r", 2, 3, '{"name":"get_weather","arguments":{"city":"a <ctrl2> b"}}', 4, 100)
    parser = _registered_parser(ergo, request)
    _, _, calls = (_stream(parser, ergo, ids, request, ids_of(ergo, "\nAssistant", 0, 1)) if streaming
                   else _parse(parser, ergo, ids, request))
    assert calls == [{"name": "get_weather", "arguments": json.dumps({"city": "a <ctrl2> b"})}]
    # A parse without token ids keeps it too, rather than guess.
    _, _, alone = ErgoParser(ergo, request.tools).parse(ergo.decode(ids), request, enable_auto_tools=True)
    assert [c.arguments for c in alone] == [json.dumps({"city": "a <ctrl2> b"})]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("tool_choice", ["none", "auto"])
def test_a_call_whose_name_is_not_a_string_is_no_call(ergo, streaming, tool_choice):
    """Review of #27. The non-streaming reasoning pass built a FunctionCall from `"name":123`, which raised and failed
    the request, even with tool_choice none. Such a call is now no call, like a body that is not JSON."""
    request = _request(tools=WEATHER, tool_choice=tool_choice)
    ids = ids_of(ergo, "r", 2, "ok", 3, '{"name":123,"arguments":{}}', 4, 100)
    for parser in (_registered_parser(ergo, request), ErgoParser(ergo, request.tools)):
        reasoning, content, calls = (_stream(parser, ergo, ids, request, ids_of(ergo, "\nAssistant", 0, 1))
                                     if streaming else _parse(parser, ergo, ids, request))
        assert (reasoning, content, calls) == ("r", "ok", []), type(parser).__name__
