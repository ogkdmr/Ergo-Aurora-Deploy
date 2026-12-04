"""scripts/toolcall_probe.py without vLLM: `run` against a stub server, the structural classifier on token ids
(the real control ids, a toy vocabulary for text), the judge, and the committed request set. Stdlib only."""
import http.server
import importlib.util
import json
import re
import threading
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location("toolcall_probe", SCRIPTS / "toolcall_probe.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

C = tp.CTRL
# Text tokens: one id per piece, far from the control ids.
PIECES = ["Let me run it.", '{"name":"Bash","arguments":', '{"command":"ls"}}', '{"command":"ls"}', " ", "ok",
          '{"name":"Bash","arguments":{"command":"ls"}}', "done", "more", "thinking", '{"name":"Bash"']
VOCAB = {1000 + i: p for i, p in enumerate(PIECES)}
ID = {p: i for i, p in VOCAB.items()}
PROMPT = [ID["ok"], C["<ctrl0>"], C["<ctrl1>"]]  # the generation header leaves reasoning open


def ids(*parts):
    """Token ids of pieces and `<ctrlN>` names."""
    return [C[p] if p in C else ID[p] for p in parts]


def decode(token_ids):
    return "".join(VOCAB[t] for t in token_ids)


def analyze(*parts, finish="stop", prompt=PROMPT):
    return tp.analyze(prompt, ids(*parts), finish, C, decode, special=[0, 2, 3, 12])


CALL = '{"name":"Bash","arguments":{"command":"ls"}}'
CASES = {  # class -> an output of it
    "ctrl3_in_reasoning": ("<ctrl3>", '{"name":"Bash","arguments":', "<ctrl2>", '{"command":"ls"}}', "<ctrl4>",
                           "<ctrl100>"),
    "truncated": ("Let me run it.", "thinking"),
    "no_ctrl2": ("Let me run it.", "done", "<ctrl100>"),
    "call_no_ctrl3": ("ok", "<ctrl2>", CALL, "<ctrl4>", "<ctrl100>"),
    "call_no_ctrl4": ("ok", "<ctrl2>", "<ctrl3>", CALL, "<ctrl100>"),
    "bad_json": ("ok", "<ctrl2>", "<ctrl3>", '{"name":"Bash","arguments":', "<ctrl4>", "<ctrl100>"),
    "multiple_calls": ("ok", "<ctrl2>", "<ctrl3>", CALL, "<ctrl4>", "<ctrl3>", CALL, "<ctrl4>", "<ctrl100>"),
    "call": ("Let me run it.", "<ctrl2>", "<ctrl3>", CALL, "<ctrl4>", "<ctrl100>"),
    "content": ("ok", "<ctrl2>", "done", "<ctrl100>"),
    "other": ("ok", "<ctrl2>", "done", "<ctrl0>", "<ctrl100>"),
}


@pytest.mark.parametrize("cls", tp.CLASSES)
def test_every_class_has_an_example_that_lands_in_it(cls):
    parts = CASES[cls]
    an = analyze(*parts, finish="length" if cls == "truncated" else "stop")
    assert an["class"] == cls, an


def test_the_toy_027_shape():
    """Job 9159761, toy-027: the call opened in reasoning and <ctrl2> came inside its body."""
    an = analyze(*CASES["ctrl3_in_reasoning"])
    assert an["skeleton"] == "<3>~<2>~<4><100>"
    assert an["flags"] == {"ctrl2_inside_call": 1}
    (call,) = an["calls"]
    assert call["opened_in"] == "reasoning" and call["inside"] == ["<ctrl2>"] and call["closed"]
    assert call["valid"] and (call["name"], call["arguments"]) == ("Bash", {"command": "ls"})  # the model meant it
    assert an["reasoning"] == an["content"] == ""


@pytest.mark.parametrize("parts, flag", [
    (("Let me run it.", "<ctrl3>", CALL, "<ctrl4>", "<ctrl2>", "done", "<ctrl100>"), "ctrl2_after_call"),
    (("Let me run it.", "<ctrl3>", CALL, "<ctrl4>", "<ctrl100>"), "ctrl2_never"),
])
def test_where_ctrl2_fell_after_a_call_opened_in_reasoning(parts, flag):
    an = analyze(*parts)
    assert an["class"] == "ctrl3_in_reasoning" and an["flags"] == {flag: 1}


def test_thinking_off_starts_in_content():
    an = analyze("done", "<ctrl100>", prompt=PROMPT + [C["<ctrl2>"]])
    assert (an["start"], an["class"], an["content"]) == ("content", "content", "done")


def test_reopened_reasoning_and_truncation_inside_a_call():
    an = analyze("ok", "<ctrl2>", "done", "<ctrl1>", "more", "<ctrl2>", "ok", "<ctrl100>")
    assert an["class"] == "content" and an["flags"] == {"reopened_reasoning": 1}
    assert (an["reasoning"], an["content"]) == ("okmore", "doneok")
    an = analyze("ok", "<ctrl2>", "<ctrl3>", '{"name":"Bash","arguments":', finish="length")
    assert an["class"] == "truncated" and an["flags"] == {"truncated_in_call": 1}


def test_stray_tokens_make_other():
    for parts, flag in [(("ok", "<ctrl2>", "done", "<ctrl2>", "ok", "<ctrl100>"), "extra_ctrl2"),
                        (("ok", "<ctrl1>", "<ctrl2>", "done", "<ctrl100>"), "stray_ctrl1")]:
        an = analyze(*parts)
        assert an["class"] == "other" and an["flags"] == {flag: 1}, an
    an = tp.analyze(PROMPT, [ID["ok"], C["<ctrl2>"], 12, ID["done"], C["<ctrl100>"]], "stop", C, decode, [12])
    assert an["class"] == "other" and an["flags"] == {"stray_special": 1} and an["skeleton"] == "~<2><sp12>~<100>"


def result(reasoning="", content="", calls=()):
    return {"reasoning": reasoning, "content": content, "calls": [{"name": n, "arguments": a} for n, a in calls]}


def test_judge_names_what_the_parser_lost():
    toy = analyze(*CASES["ctrl3_in_reasoning"])
    # what the server streamed for toy-027 (see tests/chat/test_toolcall_classify.py)
    seen = result('<ctrl3>{"name":"Bash","arguments":', '{"command":"ls"}}')
    assert tp.judge(toy, seen) == ["call_lost", "call_in_content", "call_in_reasoning", "ctrl_text"]
    assert tp.judge(toy, result(calls=[("Bash", '{"command": "ls"}')])) == []    # recovered as a call
    assert tp.judge(analyze(*CASES["no_ctrl2"]), result("Let me run it.done<ctrl100>")) == ["no_answer", "ctrl_text"]
    bare = analyze(*CASES["call_no_ctrl3"])
    assert tp.judge(bare, result("ok", CALL)) == ["call_lost", "call_in_content"]
    assert tp.judge(analyze(*CASES["bad_json"]), result("ok", calls=[("Bash", "")])) == ["call_garbled"]
    other = analyze(*CASES["other"])
    assert tp.judge(other, result("ok", "done<ctrl0>")) == ["ctrl_text"]          # text kept, a token leaked
    assert tp.judge(other, result("ok", "")) == ["no_answer", "content_lost"]
    assert tp.judge(analyze(*CASES["call"]), result("Let me run it.", calls=[("Bash", '{"command":"ls"}')])) == []


def test_text_the_model_wrote_is_not_a_control_token_leak():
    """The model may write "<ctrl3>" as text (plain text tokens): that is content, not a leak."""
    vocab = {**VOCAB, 2000: "see <ctrl3> here"}
    an = tp.analyze(PROMPT, [ID["ok"], C["<ctrl2>"], 2000, C["<ctrl100>"]], "stop", C,
                    lambda t: "".join(vocab[i] for i in t))
    assert an["class"] == "content" and tp.judge(an, result("ok", "see <ctrl3> here")) == []


def test_compact_logprobs_keeps_positions_where_control_tokens_count():
    lp = {"tokens": ["token_id:1005", "token_id:9", "token_id:1006"],
          "token_logprobs": [-0.1, -2.0, -0.01],
          "top_logprobs": [{"token_id:1005": -0.1, "token_id:9": -9.0, "token_id:10": -12.0},
                           {"token_id:9": -2.0, "token_id:10": -0.2},
                           {"token_id:1006": -0.01, "token_id:9": -5.0}]}
    assert tp.compact_logprobs(lp) == [[1, 9, -2.0, {9: -2.0, 10: -0.2}], [2, 1006, -0.01, {9: -5.0}]]
    assert tp.compact_logprobs(None) is None


# ---- `run` against a stub vLLM ----

class FakeVllm(http.server.BaseHTTPRequestHandler):
    """/tokenize gives each request's messages a distinct prompt; /v1/completions answers a call (token ids
    and their text) after `server.delay` s, or `server.fail` as an HTTP error. Requests are recorded."""

    def reply(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"data": [{"id": "ergo", "max_model_len": self.server.max_len}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        with self.server.lock:
            self.server.seen.append((self.path, body))
        if self.path == "/tokenize":
            n = len(json.dumps(body["messages"])) % 7 + 3
            return self.reply({"tokens": list(range(100, 100 + n)), "count": n})
        time.sleep(self.server.delay)
        if self.server.fail:
            return self.reply({"error": "boom"}, self.server.fail)
        out = [ID["ok"], C["<ctrl2>"], C["<ctrl3>"], ID[CALL], C["<ctrl4>"], C["<ctrl100>"]]
        choice = {"index": 0, "text": decode([ID["ok"]]) + "<ctrl2><ctrl3>" + CALL + "<ctrl4>",
                  "token_ids": out, "finish_reason": "stop", "stop_reason": None}
        if body.get("logprobs"):
            choice["logprobs"] = {"tokens": [f"token_id:{t}" for t in out], "token_logprobs": [-0.5] * len(out),
                                  "top_logprobs": [{"token_id:9": -0.5}] * len(out)}
        self.reply({"choices": [choice], "usage": {"prompt_tokens": 5, "completion_tokens": len(out)}})

    def log_message(self, *args):
        pass


@pytest.fixture
def fake():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    server.seen, server.lock, server.delay, server.fail, server.max_len = [], threading.Lock(), 0.0, 0, 65536
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


REQUESTS = [
    {"id": "a-turn1", "harness": "a", "api": "chat.completions", "turn": 1, "expect": "call", "prompt_tokens": 4,
     "body": {"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function", "function": {
         "name": "Bash", "parameters": {"type": "object", "properties": {}}}}], "tool_choice": "auto"}},
    {"id": "b-turn2", "harness": "b", "api": "responses", "turn": 2, "expect": "answer",
     "body": {"messages": [{"role": "user", "content": "yy"}], "chat_template_kwargs": {"enable_thinking": True}}},
]


def probe(fake, tmp_path, *args):
    reqs = tmp_path / "requests.jsonl"
    reqs.write_text("".join(json.dumps(r) + "\n" for r in REQUESTS))
    out = tmp_path / "raw.jsonl"
    rc = tp.main(["run", f"http://127.0.0.1:{fake.server_port}", "--requests", str(reqs), "--out", str(out), *args])
    return rc, [json.loads(line) for line in out.read_text().splitlines()]


def test_run_samples_each_request_n_times_from_its_rendered_ids(fake, tmp_path, capsys):
    rc, recs = probe(fake, tmp_path, "--n", "3", "--parallel", "2")
    assert rc == 0
    assert [r["type"] for r in recs[:3]] == ["meta", "prompt", "prompt"] and recs[-1]["type"] == "done"
    meta, prompts = recs[0], {r["request"]: r for r in recs if r["type"] == "prompt"}
    assert (meta["temperature"], meta["top_p"], meta["max_tokens"], meta["ctrl_ids"]) == (1.0, 0.99, 2048, tp.CTRL)
    tokenize = [b for path, b in fake.seen if path == "/tokenize"]
    assert tokenize[0] == {"model": "ergo", "messages": REQUESTS[0]["body"]["messages"], "add_generation_prompt": True,
                           "tools": REQUESTS[0]["body"]["tools"]}
    assert tokenize[1]["chat_template_kwargs"] == {"enable_thinking": True}
    # the prompt line keeps what the replay needs (tools, tool_choice, kwargs), not the messages
    assert prompts["a-turn1"]["body"] == {"tools": REQUESTS[0]["body"]["tools"], "tool_choice": "auto"}
    n = len(json.dumps(REQUESTS[0]["body"]["messages"])) % 7 + 3       # what the stub's /tokenize gave
    assert prompts["a-turn1"]["prompt_token_ids"] == list(range(100, 100 + n)) == prompts["a-turn1"]["prompt_token_ids"]
    assert prompts["a-turn1"]["prompt_tokens"] == n
    outputs = [r for r in recs if r["type"] == "output"]
    assert sorted((r["request"], r["rep"]) for r in outputs) == [(i, k) for i in ("a-turn1", "b-turn2") for k in range(3)]
    for path, body in fake.seen:
        if path == "/v1/completions":
            assert body["prompt"] in [p["prompt_token_ids"] for p in prompts.values()]
            assert (body["skip_special_tokens"], body["return_token_ids"], body["temperature"], body["top_p"],
                    body["max_tokens"]) == (False, True, 1.0, 0.99, 2048)
            assert "seed" not in body and "logprobs" not in body
    assert outputs[0]["token_ids"][-1] == C["<ctrl100>"] and outputs[0]["finish_reason"] == "stop"
    assert recs[-1] == dict(recs[-1], outputs=6, errors=0, skipped=0)
    assert "a-turn1: 3 outputs, 0 errors" in capsys.readouterr().out


def test_run_interleaves_requests_and_stops_at_the_time_budget(fake, tmp_path):
    fake.delay = 0.3
    rc, recs = probe(fake, tmp_path, "--n", "20", "--parallel", "1", "--time-budget", "0.5")
    outputs = [r for r in recs if r["type"] == "output"]
    assert rc == 0 and 1 <= len(outputs) <= 4, len(outputs)          # skipped samples are not failures
    assert [r["request"] for r in outputs][:2] == ["a-turn1", "b-turn2"][:len(outputs[:2])]
    assert recs[-1]["skipped"] == 40 - len(outputs)


def test_run_records_failed_requests_and_exits_1(fake, tmp_path, capsys):
    fake.fail = 500
    rc, recs = probe(fake, tmp_path, "--n", "2")
    errors = [r for r in recs if r["type"] == "error"]
    assert rc == 1 and len(errors) == 4 and "HTTP 500 on /v1/completions" in errors[0]["error"]
    assert recs[-1]["type"] == "done" and recs[-1]["errors"] == 4


def test_run_flags_a_prompt_that_renders_to_another_length(fake, tmp_path, capsys):
    rc, recs = probe(fake, tmp_path, "--n", "1", "--only", "a-turn1")
    (prompt,) = [r for r in recs if r["type"] == "prompt"]
    assert prompt["prompt_tokens"] != 4 and "the request set says 4" in prompt["note"]
    assert "WARNING a-turn1: rendered to" in capsys.readouterr().out


def test_run_refuses_what_does_not_fit_and_unknown_requests(fake, tmp_path):
    fake.max_len = 100
    with pytest.raises(SystemExit, match="max_model_len 100"):
        probe(fake, tmp_path, "--n", "1")
    with pytest.raises(SystemExit, match="no request"):
        probe(fake, tmp_path, "--only", "nope")


def test_run_asks_for_control_token_logprobs_and_seeds_when_told(fake, tmp_path):
    rc, recs = probe(fake, tmp_path, "--n", "2", "--only", "a-turn1", "--ctrl-logprobs", "--seed", "7")
    bodies = [b for path, b in fake.seen if path == "/v1/completions"]
    assert rc == 0 and sorted(b["seed"] for b in bodies) == [7, 1007]
    assert all(b["logprob_token_ids"] == tp.LOGPROB_IDS and b["logprobs"] == len(tp.LOGPROB_IDS)
               and b["return_tokens_as_token_ids"] for b in bodies)
    out = [r for r in recs if r["type"] == "output"][0]
    assert [row[1] for row in out["ctrl_logprobs"]] == [ID["ok"], 9, 10, ID[CALL], 11, 248]


# ---- the committed request set ----

def test_request_set_holds_both_turns_of_each_harness():
    reqs = [json.loads(line) for line in tp.DEFAULT_REQUESTS.read_text().splitlines()]
    assert {(r["harness"], r["api"]) for r in reqs} == {
        ("openclaude", "chat.completions"), ("codex", "responses"), ("claude_code", "messages")}
    for r in reqs:
        body = r["body"]
        assert r["id"] == f"{r['harness']}-turn{r['turn']}" and r["expect"] == ("call" if r["turn"] == 1 else "answer")
        assert body["tools"] and body["messages"][-1]["role"] == ("user" if r["turn"] == 1 else "tool")
        assert not {"temperature", "top_p", "max_tokens", "stream"} & set(body)   # the probe samples
        assert r["harness_sampling"].keys() <= {"max_tokens", "max_completion_tokens", "max_output_tokens"}, r["id"]
        text = json.dumps(body)   # the agent's workdir is the failed task's in job 9159761, not the capture's
        assert "/var/tmp/pbs.9159761." in text and not re.search(r"(?<!/var)/tmp/", text), r["id"]
        if r["turn"] == 2:
            call = next(m for m in body["messages"] if m["role"] == "assistant")["tool_calls"][0]
            assert body["messages"][-1]["tool_call_id"] == call["id"]
    assert {r["prompt_tokens"] for r in reqs if r["id"] in ("openclaude-turn1", "claude_code-turn1")} == {3170, 3310}
