"""Any split of an output into deltas parses as one token per delta does, and as the non-streaming parse (#20).

A busy server merges deltas (vLLM's RequestOutputCollector), so one delta can hold any number of control tokens.
Outputs here are random sequences of text and control tokens, well-formed or not. Each is parsed by the server's
DelegatingParser and by ErgoParser alone: streamed one token per delta, split at random points, in one delta, and
non-streaming (on the server also /v1/responses' final parse with the streamed parser). All must agree, and the server
must give what ErgoParser gives. Two differences come from vLLM and stay (data/parser_golden.json pins them on
well-formed turns): a call whose body is not a JSON object streams with empty arguments but parses with the raw body,
and the server's non-streaming parse drops whitespace-only content next to calls. A turn that never leaves reasoning
answers with its reasoning (on by default), which a stream has already sent as reasoning: it keeps it there, where
the non-streaming parse moves it.
"""
import importlib.util
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
pytest.importorskip("hypothesis")
from conftest import ids_of
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location("toolcall_probe", SCRIPTS / "toolcall_probe.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

EXAMPLES = int(os.environ.get("ERGO_SPLIT_EXAMPLES", "150"))
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {
             "type": "object", "properties": {"x": {"type": "integer"}}}}},
         {"type": "function", "function": {"name": "g", "parameters": {"type": "object", "properties": {}}}}]
TEXT = ["a", " b", "c d", "\n", "ok", "é", "思", "<", "{", "}", '"', '{"name":"f","arguments":{"x":1}}',
        '{"name":"g","arguments":{}}', '{"name":"f"', ',"arguments":{"x":2}}', '{"x":3}']
CTRL = st.sampled_from([0, 1, 2, 2, 3, 3, 4, 4])   # <ctrlN> as N
END = st.sampled_from(["<ctrl100>", "<ctrl100>", "<eos>", "length"])
# Free sequences of parts, and turn-shaped ones: text runs between control tokens (in turn order or not).
PARTS = st.one_of(st.lists(st.one_of(CTRL, st.sampled_from(TEXT)), min_size=1, max_size=12),
                  st.lists(st.tuples(st.sampled_from(TEXT), CTRL), min_size=1, max_size=6).map(
                      lambda runs: [part for run in runs for part in run]))


@pytest.fixture(scope="module")
def replayer(ergo):
    return tp.Replayer(None, tokenizer=ergo)


@pytest.fixture(scope="module")
def prompts(ergo):
    from vllm_ergo_xpu.renderer import encode_ergo_messages

    messages = [{"role": "user", "content": "hi"}]
    return {thinking: encode_ergo_messages(messages, ergo, tools=TOOLS, thinking=thinking)
            for thinking in (True, False)}


def comparable(result):
    """A parse result, up to the two differences vLLM keeps between deliveries (module docstring)."""
    def args(arguments):
        try:
            value = json.loads(arguments)
        except ValueError:
            value = None
        return value if isinstance(value, dict) else "<not a JSON object>"

    calls = [(c["name"], args(c["arguments"])) for c in result["calls"]]
    content = result["content"] if result["content"].strip() or not calls else ""
    reasoning = "" if content and content == result["reasoning"] and not calls else result["reasoning"]   # promoted
    return {"reasoning": reasoning, "content": content, "calls": calls}


@pytest.mark.parametrize("env", [{}, {"ERGO_PARSER_PROMOTE_REASONING": "0"}, {"ERGO_PARSER_RECOVER": "1"}],
                         ids=["default", "promotion_off", "recover"])
@settings(max_examples=EXAMPLES, deadline=None, derandomize=True, database=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(parts=PARTS, end=END, thinking=st.booleans(), data=st.data())
@example(parts=["r", 2, "a", 1, "more", 2, "b"], end="<ctrl100>", thinking=True, data=None)   # 5 then 3 tokens
@example(parts=[3, '"', '"', 4], end="<ctrl100>", thinking=False, data=None)   # a JSON string as the call body
def test_any_split_parses_like_single_tokens_and_like_non_streaming(replayer, prompts, parts, end, thinking, data,
                                                                    env, monkeypatch):
    for name, value in env.items():   # the parsers read them when built, below
        monkeypatch.setenv(name, value)
    tok = replayer.tok
    out = ids_of(tok, *parts) + {"<ctrl100>": [tok.control_ids["<ctrl100>"]], "<eos>": [tok.eos_token_id]}.get(end, [])
    if data is None:
        cuts = {5}
    else:
        cuts = data.draw(st.sets(st.integers(1, len(out) - 1))) if len(out) > 1 else set()
    finish = "length" if end == "length" else "stop"
    body = {"tools": TOOLS} if thinking else {"tools": TOOLS, "chat_template_kwargs": {"enable_thinking": False}}
    prompt = prompts[thinking]

    results = {}
    for name, make in (("server", replayer.server), ("engine", replayer.engine)):
        results[name] = replayer.stream(*make(body), prompt, out, finish, 1)
        assert comparable(replayer.stream(*make(body), prompt, out, finish, 1, cuts=cuts)) \
            == comparable(results[name]), f"{name}, deltas cut at {sorted(cuts)}"
        assert comparable(replayer.stream(*make(body), prompt, out, finish, len(out))) \
            == comparable(results[name]), f"{name}, one delta"
        assert comparable(replayer.full(*make(body), prompt, out, finish)) == comparable(results[name]), \
            f"{name}, non-streaming"
    assert comparable(results["server"]) == comparable(results["engine"])
    parser, request = replayer.server(body)   # /v1/responses parses again with the parser that streamed
    replayer.stream(parser, request, prompt, out, finish, 1, cuts=cuts)
    assert comparable(replayer.full(parser, request, prompt, out, finish)) == comparable(results["server"])
