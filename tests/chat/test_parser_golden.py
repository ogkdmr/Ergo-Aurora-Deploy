"""Well-formed Ergo turns parse byte-identically on every server path (issue #20).

data/parser_golden.json pins what the `ergo` parsers made of well-formed turns before the #20 parser fixes, on each
path scripts/toolcall_probe.py replays: `stream` (the server's DelegatingParser, one token per delta), `stream/K`
(merged deltas of K tokens), `full` (non-streaming), `responses_final` (/v1/responses' last parse with the streamed
parser), `engine_stream` and `engine_full` (ErgoParser alone). The fixes change what malformed outputs parse to, so
none of these may move. The turns are the well-formed outputs of the other tests/chat modules and synthetic ones: a
reasoning block closed by <ctrl2>, content, then zero or more calls, ended by <ctrl100> or <eos> (or cut by
max_tokens), with thinking on or off, tool_choice auto or none. `python tests/chat/test_parser_golden.py --write`
made the file with the parser before the fixes; rebuilding it to make this test pass defeats it.

One fix does change three of these turns on purpose: those cut by max_tokens while reasoning never left reasoning,
so they answer with their reasoning (ERGO_PARSER_PROMOTE_REASONING, on by default). With it off, every turn parses as
pinned; ERGO_PARSER_RECOVER=1 changes none.
"""
import importlib.util
import json
import random
import sys
from functools import cache
from pathlib import Path

import pytest

pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
from conftest import ids_of

GOLDEN = Path(__file__).parent / "data" / "parser_golden.json"
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location("toolcall_probe", SCRIPTS / "toolcall_probe.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

CHUNKS = [1, 2, 3, 5, 8]
EOS = -1   # in `parts`: the <eos> id (an int N is <ctrlN>, a str is text)
OPENCLAUDE = json.loads(tp.DEFAULT_REQUESTS.read_text().splitlines()[0])["body"]   # toy-027's request
WEATHER = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "array"}}}}}]
TOOLS = {"openclaude": OPENCLAUDE["tools"], "weather": WEATHER, "none": None}
MESSAGES = {"openclaude": OPENCLAUDE["messages"], "weather": [{"role": "user", "content": "Weather in Paris and Zürich?"}],
            "none": [{"role": "user", "content": "hi"}]}

TOY_CALL = '{"name":"Bash","arguments":{"command":"printf \'%s\' \'swarm\' | rev","description":"Reverse the word swarm"}}'
CALLS = {
    "openclaude": [
        '{"name":"Bash","arguments":{"command":"ls -la","description":"List the files"}}',
        TOY_CALL,
        '{"name": "Bash", "arguments": {"command": "echo \\"hi\\"\\n", "timeout": 5000}}',
        '{"name":"Read","arguments":{"file_path":"/tmp/a b/ü.txt","limit":10,"offset":null}}',
        '{"name":"Bash","arguments":{}}',
        '{"name":"TodoWrite","arguments":{"todos":[{"content":"x","status":"pending","activeForm":"Doing x"}]}}',
    ],
    "weather": [
        '{"name":"get_weather","arguments":{"city":"Paris"}}',
        '{"name":"get_weather","arguments":{"city":"Zürich","days":[1,2]}}',
        '{"name":"get_weather","arguments":{"city":"Oslo","days":"[3]"}}',
    ],
}
REASONING = ["I should list the files first.", "Let me think.\n\nThe user wants the word reversed: s-w-a-r-m.", "",
             "  ", "思考中…考える ✓", 'The schema says {"type": "object"}.', "x" * 300]
CONTENT = ["", "Checking.", "The reversed word is mraws.", "\n", "Résumé: naïve café ✓",
           '{"id": "toy-027", "reversed": "mraws"}', "Line 1\nLine 2\n"]


def _turn(id_, parts, finish="stop", thinking=True, tools="openclaude", tool_choice=None):
    return {"id": id_, "parts": parts, "finish": finish, "thinking": thinking, "tools": tools,
            "tool_choice": tool_choice}


def _calls(calls):
    return [part for call in calls for part in (3, call, 4)]


def corpus():
    """The well-formed turns: those of the other tests/chat modules, then synthetic ones (seeded)."""
    turns = [
        # test_toolcall_classify.CASES, the well-formed classes
        _turn("classify-call", ["I'll run it.", 2, *_calls([TOY_CALL]), 100]),
        _turn("classify-multiple_calls", ["ok", 2, *_calls([TOY_CALL, TOY_CALL.replace("swarm", "forge")]), 100]),
        _turn("classify-content", ["ok", 2, '{"id": "toy-027", "word": "swarm", "reversed": "mraws", "length": 5}', 100]),
        _turn("classify-truncated", ["I should think about this for a while"], finish="length"),
        # test_parser: two calls, thinking off, content that only looks like control tokens
        _turn("parser-two-calls", ["I should call the tool twice.\n", 2, "Checking both.\n", *_calls(CALLS["weather"][:2]),
                                   100], tools="weather"),
        _turn("parser-thinking-off", ["126", 100], thinking=False, tools="none"),
        _turn("parser-lookalike-content", ["r", 2, 'see <ctrl3>{"name":"get_weather","arguments":{}}<ctrl4>', 100],
              tools="weather"),
    ]
    rng = random.Random(20)
    for tools in ("openclaude", "weather"):
        for n in range(16):
            calls = [rng.choice(CALLS[tools]) for _ in range(n % 4)]   # 0-3 calls
            end = EOS if n % 7 == 6 else 100
            turns.append(_turn(f"{tools}-{n}", [rng.choice(REASONING), 2, rng.choice(CONTENT), *_calls(calls), end],
                               tools=tools))
        for k in range(3):   # thinking off: content and calls only
            calls = [rng.choice(CALLS[tools]) for _ in range(k)]
            turns.append(_turn(f"{tools}-thinking-off-{k}", [rng.choice(CONTENT), *_calls(calls), 100], thinking=False,
                               tools=tools))
        call = rng.choice(CALLS[tools])
        turns += [   # cut by max_tokens in reasoning, in content, in a call; tool_choice none
            _turn(f"{tools}-cut-reasoning", [rng.choice(REASONING[:2])], finish="length", tools=tools),
            _turn(f"{tools}-cut-content", [REASONING[0], 2, CONTENT[2]], finish="length", tools=tools),
            _turn(f"{tools}-cut-call", [REASONING[0], 2, CONTENT[1], 3, call[:len(call) // 2]], finish="length",
                  tools=tools),
            _turn(f"{tools}-tool-choice-none", [REASONING[0], 2, CONTENT[1], *_calls([call]), 100], tools=tools,
                  tool_choice="none"),
        ]
    return turns


def _ids(tok, parts):
    ids = []
    for part in parts:
        ids += [tok.eos_token_id] if part == EOS else ids_of(tok, part)
    return ids


@cache
def _prompt(tok, tools, thinking):
    from vllm_ergo_xpu.renderer import encode_ergo_messages

    return tuple(encode_ergo_messages(MESSAGES[tools], tok, tools=TOOLS[tools], thinking=thinking))


def replay(replayer, turn):
    """(output ids, {path: result}) of one turn, through the probe's replay of the server's parsers."""
    tok = replayer.tok
    body = {k: v for k, v in (("tools", TOOLS[turn["tools"]]), ("tool_choice", turn["tool_choice"])) if v}
    if not turn["thinking"]:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    out = _ids(tok, turn["parts"])
    prompt = list(_prompt(tok, turn["tools"], turn["thinking"]))
    return out, replayer.replay(body, prompt, out, turn["finish"], CHUNKS)


GOLDEN_TURNS = json.loads(GOLDEN.read_text())["turns"] if GOLDEN.exists() else []


@pytest.fixture(scope="module")
def replayer(ergo):
    return tp.Replayer(None, tokenizer=ergo)


def test_the_golden_file_holds_this_corpus():
    """Every turn of the corpus is pinned, with the parts it was made from."""
    keys = ("id", "parts", "finish", "thinking", "tools", "tool_choice")
    assert [{k: t[k] for k in keys} for t in GOLDEN_TURNS] == json.loads(json.dumps(corpus()))


STREAMED = ("stream", "engine_stream", *(f"stream/{k}" for k in CHUNKS if k != 1))


def promoted(turn):
    """The pinned results with the reasoning promoted, for a turn that never leaves reasoning: the stream sends the
    text again as content at the end, the non-streaming parses move it to content."""
    if not turn["thinking"] or 2 in turn["parts"]:
        return turn["results"]
    return {path: {"reasoning": r["reasoning"] if path in STREAMED else "", "content": r["reasoning"],
                   "calls": r["calls"]} for path, r in turn["results"].items()}


@pytest.mark.parametrize("promote, recover", [("0", "0"), ("1", "0"), ("1", "1")],
                         ids=["promotion_off", "default", "recover"])
@pytest.mark.parametrize("turn", GOLDEN_TURNS, ids=[t["id"] for t in GOLDEN_TURNS])
def test_well_formed_turns_parse_as_before_the_fixes(replayer, turn, promote, recover, monkeypatch):
    monkeypatch.setenv("ERGO_PARSER_PROMOTE_REASONING", promote)
    monkeypatch.setenv("ERGO_PARSER_RECOVER", recover)
    out, results = replay(replayer, turn)
    assert out == turn["ids"]   # same tokenizer, same output
    assert results == (turn["results"] if promote == "0" else promoted(turn))


def test_only_turns_cut_in_reasoning_are_promoted():
    assert sorted(t["id"] for t in GOLDEN_TURNS if promoted(t) != t["results"]) == [
        "classify-truncated", "openclaude-cut-reasoning", "weather-cut-reasoning"]


if __name__ == "__main__" and sys.argv[1:] == ["--write"]:
    import os

    from vllm_ergo_xpu.tokenizer import ErgoTokenizer

    rp = tp.Replayer(None, tokenizer=ErgoTokenizer.from_pretrained(os.environ["MODEL"]))
    turns = []
    for turn in corpus():
        out, results = replay(rp, turn)
        turns.append({**turn, "ids": out, "results": results})
    GOLDEN.parent.mkdir(exist_ok=True)
    lines = ",\n".join(json.dumps(t, ensure_ascii=False) for t in turns)   # a turn per line
    GOLDEN.write_text(f'{{"turns": [\n{lines}\n]}}\n')
    print(f"wrote {len(turns)} turns to {GOLDEN}")
