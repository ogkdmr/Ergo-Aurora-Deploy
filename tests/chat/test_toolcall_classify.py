"""scripts/toolcall_probe.py classify on synthetic raw outputs, one per class, in the real tokenizer's ids, replayed
through the `ergo` parsers as vLLM 0.26 serves them (issue #20). The parser bugs these outputs showed are tests;
the strict xfails left are the ones not fixed yet (README, docs/JOURNAL.md)."""
import http.server
import importlib.util
import json
import re
import threading
from pathlib import Path

import pytest

pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
from conftest import MODEL, ids_of

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location("toolcall_probe", SCRIPTS / "toolcall_probe.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

REQUEST = json.loads(tp.DEFAULT_REQUESTS.read_text().splitlines()[0])   # openclaude-turn1: toy-027's own prompt
CALL = '{"name":"Bash","arguments":{"command":"printf \'%s\' \'swarm\' | rev","description":"Reverse the word swarm"}}'
HEAD = '{"name":"Bash","arguments":'
# What OpenClaude got as its final answer for toy-027 in job 9159761 (31 output tokens).
TOY_027_ANSWER = CALL[len(HEAD):]
ANSWER = '{"id": "toy-027", "word": "swarm", "reversed": "mraws", "length": 5}'


@pytest.fixture(scope="module")
def replayer(ergo):
    return tp.Replayer(None, tokenizer=ergo)


@pytest.fixture(scope="module")
def prompt(ergo):
    from vllm_ergo_xpu.renderer import encode_ergo_messages

    ids = encode_ergo_messages(REQUEST["body"]["messages"], ergo, tools=REQUEST["body"]["tools"])
    assert len(ids) == REQUEST["prompt_tokens"] == 3170
    return ids


def classify(replayer, prompt, out, finish="stop", chunks=(1,)):
    tok = replayer.tok
    an = tp.analyze(prompt, out, finish, tok.control_ids | {"<eos>": tok.eos_token_id}, tok.decode,
                    tok.all_special_ids)
    res = replayer.replay(REQUEST["body"], prompt, out, finish, list(chunks))
    return an, res, {path: tp.judge(an, r) for path, r in res.items()}


# class -> (output parts: text and <ctrlN> as N, finish reason, what `stream` and `full` lose today). A turn that never
# leaves reasoning and ends with <ctrl100> (no_ctrl2) answers with its reasoning (ERGO_PARSER_PROMOTE_REASONING, on by
# default); one cut by max_tokens (truncated) doesn't.
CASES = {
    "call": (["I'll run it.", 2, 3, CALL, 4, 100], "stop", [], []),
    "ctrl3_in_reasoning": ([3, HEAD, 2, TOY_027_ANSWER, 4, 100], "stop",
                           ["call_lost", "call_in_content", "call_in_reasoning"],
                           ["call_lost", "call_in_content", "call_in_reasoning"]),
    "truncated": (["I should think about this for a while"], "length", ["no_answer"], ["no_answer"]),
    "no_ctrl2": ([f"The output is mraws. {ANSWER}", 100], "stop", [], []),
    "call_no_ctrl3": (["ok", 2, CALL, 4, 100], "stop", ["call_lost", "call_in_content"],
                      ["call_lost", "call_in_content"]),
    "call_no_ctrl4": (["ok", 2, 3, CALL, 100], "stop", [], []),
    "bad_json": (["ok", 2, 3, CALL[:-1], 4, 100], "stop", ["call_garbled"], ["call_garbled"]),
    "multiple_calls": (["ok", 2, 3, CALL, 4, 3, CALL.replace("swarm", "forge"), 4, 100], "stop", [], []),
    "content": (["ok", 2, ANSWER, 100], "stop", [], []),
    "other": (["ok", 2, "a", 0, "b", 100], "stop", [], []),
}


@pytest.mark.parametrize("cls", tp.CLASSES)
def test_each_class_and_what_the_server_makes_of_it(replayer, prompt, cls):
    """The class from the token ids, and what the server's parsers lose of it today (stream: chat and responses
    SSE; full: non-streaming). A parser fix changes these on purpose."""
    parts, finish, stream, full = CASES[cls]
    an, res, verdicts = classify(replayer, prompt, ids_of(replayer.tok, *parts), finish, chunks=(1, 3, 8))
    assert an["class"] == cls
    assert (verdicts["stream"], verdicts["full"]) == (stream, full), res
    assert res["responses_final"] == res["full"]            # /v1/responses' last parse matches a fresh one
    assert res["stream/3"] == res["stream/8"] == res["stream"]


def test_the_toy_027_answer_comes_back_exactly(replayer, prompt):
    """Job 9159761, toy-027: <ctrl3> opened the call in reasoning, <ctrl2> came after `"arguments":`. The
    server streams the rest of the body as content: OpenClaude's answer, byte for byte, in its 31 tokens. (The
    server then also left `<ctrl3>` in the reasoning; it no longer does.)"""
    out = ids_of(replayer.tok, 3, HEAD, 2, TOY_027_ANSWER, 4, 100)
    assert len(out) == 31
    an, res, _ = classify(replayer, prompt, out)
    assert an["skeleton"] == "<3>~<2>~<4><100>" and an["flags"] == {"ctrl2_inside_call": 1}
    assert res["stream"] == {"reasoning": HEAD, "content": TOY_027_ANSWER, "calls": []}
    # The canonical tokenization puts `":{"` in one token: the split needs the model's own `":` `{"`.
    assert replayer.tok.encode(CALL) != ids_of(replayer.tok, HEAD, TOY_027_ANSWER)


# ---- parser bugs, shown on synthetic outputs (strict xfails: a fix must remove the marker) ----

LEAKS = {  # output -> paths of the server whose result held control-token text the output never wrote as text
    "ctrl3_ctrl4_in_reasoning": (["Let me run it.", 3, CALL, 4, 100], ("stream", "full")),
    "turn_ends_in_reasoning": (["The output is mraws.", 100], ("stream",)),
    "stray_ctrl4_in_content": (["ok", 2, CALL, 4, 100], ("full", "responses_final")),
    "stray_ctrl0_in_content": (["ok", 2, "a", 0, "b", 100], ("full", "responses_final")),
}


@pytest.mark.parametrize("case, path", [(c, p) for c, (_, paths) in LEAKS.items() for p in paths])
def test_no_control_token_text_reaches_a_field(replayer, prompt, case, path):
    """The reasoning adapter ran with skip_tool_parsing, which keeps <ctrl3>/<ctrl4> and dropped tokens as text,
    and the DelegatingParser answered with that text when the tool pass found no call. Each path now gives what
    ErgoParser alone gives."""
    an, res, verdicts = classify(replayer, prompt, ids_of(replayer.tok, *LEAKS[case][0]))
    assert "ctrl_text" not in verdicts["engine_stream"] + verdicts["engine_full"]   # the engine itself is clean
    assert "ctrl_text" not in verdicts[path], res[path]
    assert res[path] == res["engine_stream" if path == "stream" else "engine_full"]


@pytest.mark.parametrize("chunk", [4, 5])
def test_coalesced_deltas_parse_like_single_tokens(replayer, prompt, chunk):
    """A busy server merges deltas. Reasoning reopened in content right after <ctrl2> (the parser's own `<ctrl1>`
    rule) must parse the same in a merged delta. It didn't: after <ctrl2> the DelegatingParser handed the tool
    adapter the reasoning pass's content text, which lacked the <ctrl1> it consumed, with all the delta's ids, so
    "more" moved to content with a literal <ctrl2> (chunk 4), or the first reasoning was replaced (chunk 5).
    test_parser_splits checks any split of any output."""
    out = ids_of(replayer.tok, "r", 2, "a", 1, "more", 2, "b", 100)
    _, res, _ = classify(replayer, prompt, out, chunks=(1, chunk))
    assert res["stream"] == {"reasoning": "rmore", "content": "ab", "calls": []}
    assert res[f"stream/{chunk}"] == res["stream"]


@pytest.mark.parametrize("parts", [[3, HEAD, 2, TOY_027_ANSWER, 4, 100], ["Let me run it.", 3, CALL, 4, 100]],
                         ids=["toy-027", "call_in_reasoning"])
def test_a_call_split_by_ctrl2_does_not_become_the_answer(replayer, prompt, parts, monkeypatch):
    """toy-027 (job 9159761): a call opened in reasoning kept its head in reasoning and streamed its tail as content
    once <ctrl2> arrived. With ERGO_PARSER_RECOVER=1 the <ctrl3> ends reasoning and opens the call, and the <ctrl2>
    inside its body is dropped: every path gets the call. Off by default, where CASES holds: no node output had this
    shape (0 of 2,137, job 9160006)."""
    monkeypatch.setenv("ERGO_PARSER_RECOVER", "1")
    _, res, verdicts = classify(replayer, prompt, ids_of(replayer.tok, *parts), chunks=(1, 2, 3, 5, 8))
    assert all(v == [] for v in verdicts.values()), verdicts
    assert res["stream"]["calls"] == [{"name": "Bash", "arguments": json.dumps(json.loads(CALL)["arguments"])}]


# ---- the whole probe: run against a stub server that answers with real ids, then classify ----

class FakeErgo(http.server.BaseHTTPRequestHandler):
    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"data": [{"id": "ergo", "max_model_len": 65536}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path == "/tokenize":
            return self.reply({"tokens": self.server.prompt, "count": len(self.server.prompt)})
        with self.server.lock:
            out, finish = self.server.outputs[self.server.served % len(self.server.outputs)]
            self.server.served += 1
        assert body["prompt"] == self.server.prompt and body["skip_special_tokens"] is False
        self.reply({"choices": [{"index": 0, "text": "", "token_ids": out, "finish_reason": finish}],
                    "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": len(out)}})

    def log_message(self, *args):
        pass


def test_run_then_classify(replayer, prompt, tmp_path, capsys):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeErgo)
    server.prompt, server.lock, server.served = prompt, threading.Lock(), 0
    server.outputs = [(ids_of(replayer.tok, *parts), finish) for parts, finish, _, _ in CASES.values()]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    reqs = tmp_path / "requests.jsonl"
    reqs.write_text(json.dumps(REQUEST) + "\n")
    raw, report = tmp_path / "raw.jsonl", tmp_path / "report.json"
    try:
        assert tp.main(["run", f"http://127.0.0.1:{server.server_port}", "--requests", str(reqs), "--out", str(raw),
                        "--n", str(len(CASES)), "--parallel", "1"]) == 0
    finally:
        server.shutdown()
        server.server_close()
    assert tp.main(["classify", str(raw), "--json", str(report), "--chunks", "1,2", "--model-dir", MODEL]) == 0
    rows = json.loads(report.read_text())["outputs"]
    assert sorted(r["class"] for r in rows) == sorted(CASES)
    text = capsys.readouterr().out
    assert "openclaude-turn1: 3170 prompt tokens" in text and "done: 10 outputs, 0 errors" in text
    assert re.search(r"^ctrl3_in_reasoning +1 +10\.0%", text, re.M), text
    assert "[ctrl3_in_reasoning] openclaude-turn1" in text


def test_the_request_set_renders_as_recorded_through_tokenize(ergo):
    """Each request, as /tokenize parses it (TokenizeChatRequest), renders to its recorded prompt length; for
    openclaude-turn1 and claude_code-turn1 that is the swarm's own count for the failed task."""
    from vllm.entrypoints.serve.tokenize.protocol import TokenizeChatRequest

    from vllm_ergo_xpu.renderer import encode_ergo_messages
    from vllm_ergo_xpu.tokenizer import resolve_thinking

    for line in tp.DEFAULT_REQUESTS.read_text().splitlines():
        rec = json.loads(line)
        body = rec["body"]
        req = TokenizeChatRequest.model_validate({"model": "ergo", "messages": body["messages"], "tools": body["tools"],
                                                  "chat_template_kwargs": body.get("chat_template_kwargs")})
        kwargs = req.build_chat_params(None, "auto").chat_template_kwargs
        ids = encode_ergo_messages(req.messages, ergo, tools=[t.model_dump() for t in req.tools],
                                   thinking=resolve_thinking(kwargs))
        assert len(ids) == rec["prompt_tokens"], rec["id"]
        assert ergo.decode(ids).endswith("\nAssistant<ctrl0><ctrl1>"), rec["id"]   # thinking on, as they ran
