"""Job 9160006's raw outputs through the server's parsers (#20), as scripts/toolcall_probe.py classify replays them.

data/node_9160006.jsonl.gz holds the distinct raw outputs of the tool-call probe on a node, with their `count`: 2,137
samples of six agent requests (OpenClaude, Codex and Claude Code, the first turn and the turn after a tool result) at
temperature 1.0, top_p 0.99, max_tokens 2048, control tokens kept. The prompts are rendered again from
scripts/data/toolcall_requests.jsonl, as /tokenize renders them, and match the node's (their sha256). Every output is
classified from its token ids. The replay covers every malformed output and one in ten of the others;
ERGO_NODE_CORPUS=all replays all 1,454 (about a minute).
"""
import collections
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")

CORPUS = Path(__file__).parent / "data" / "node_9160006.jsonl.gz"
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location("toolcall_probe", SCRIPTS / "toolcall_probe.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

LINES = gzip.decompress(CORPUS.read_bytes()).decode().splitlines()
META, OUTPUTS = json.loads(LINES[0]), [json.loads(line) for line in LINES[1:]]
REQUESTS = {r["id"]: r for r in map(json.loads, tp.DEFAULT_REQUESTS.read_text().splitlines())}
# toolcall_classes.txt of the node run
CLASSES = {"call": 1007, "content": 1123, "no_ctrl2": 5, "call_no_ctrl3": 1, "bad_json": 1}
# class -> what an agent still loses on every path, with the default flags. The answer turns that never closed
# reasoning answer with it. The call without <ctrl3> lacks its name too (`{"command":...}<ctrl4>`): content, which the
# judge can't take for a call. The body that misses a quote (`,arguments":`) stays a garbled call.
LOSSES = {"call": [], "content": [], "no_ctrl2": [], "call_no_ctrl3": [], "bad_json": ["call_garbled"]}


@pytest.fixture(scope="module")
def prompts(ergo):
    from vllm.entrypoints.serve.tokenize.protocol import TokenizeChatRequest

    from vllm_ergo_xpu.renderer import encode_ergo_messages
    from vllm_ergo_xpu.tokenizer import resolve_thinking

    rendered = {}
    for rid, recorded in META["prompts"].items():
        body = REQUESTS[rid]["body"]
        req = TokenizeChatRequest.model_validate({"model": "ergo", "messages": body["messages"], "tools": body["tools"],
                                                  "chat_template_kwargs": body.get("chat_template_kwargs")})
        ids = encode_ergo_messages(req.messages, ergo, tools=[t.model_dump() for t in req.tools],
                                   thinking=resolve_thinking(req.build_chat_params(None, "auto").chat_template_kwargs))
        assert (len(ids), hashlib.sha256(json.dumps(ids).encode()).hexdigest()) == \
            (recorded["tokens"], recorded["sha256"]), rid
        rendered[rid] = ids
    return rendered


def _analysis(tok, prompts, out):
    return tp.analyze(prompts[out["request"]], out["token_ids"], out["finish_reason"],
                      tok.control_ids | {"<eos>": tok.eos_token_id}, tok.decode, tok.all_special_ids)


def test_the_corpus_has_the_node_run_s_classes(ergo, prompts):
    assert META["ctrl_ids"] == ergo.control_ids | {"<eos>": ergo.eos_token_id}
    classes = collections.Counter()
    for out in OUTPUTS:
        classes[_analysis(ergo, prompts, out)["class"]] += out["count"]
    assert classes == CLASSES and sum(classes.values()) == META["outputs"] == 2137


def test_what_an_agent_gets_from_each_path(ergo, prompts):
    """Every replayed output loses on each path (stream, merged deltas of 2-8 tokens, non-streaming,
    /v1/responses' final parse, ErgoParser alone) exactly what LOSSES says for its class."""
    replayer, wrong, replayed = tp.Replayer(None, tokenizer=ergo), [], collections.Counter()
    for i, out in enumerate(OUTPUTS):
        an = _analysis(ergo, prompts, out)
        if not (os.environ.get("ERGO_NODE_CORPUS") == "all" or an["class"] not in ("call", "content") or i % 10 == 0):
            continue
        res = replayer.replay(REQUESTS[out["request"]]["body"], prompts[out["request"]], out["token_ids"],
                              out["finish_reason"], [1, 2, 3, 5, 8])
        replayed[an["class"]] += 1
        for path, result in res.items():
            if (got := tp.judge(an, result)) != LOSSES[an["class"]]:
                wrong.append((out["request"], i, an["class"], path, got, result))
    assert not wrong, wrong[:5]
    assert set(replayed) == set(CLASSES)
