"""scripts/hf_reference_logits.py on CPU. Its comparison with a vLLM endpoint (stdlib only, so it runs in CI): parsing
vLLM's prompt_logprobs, the agreement numbers, and the CLI against a stub server. Its reference step (needs transformers
>= 5.26.0) on a tiny MXFP4 checkpoint, layer by layer as on the node, against transformers' from_pretrained of the same
weights in the BF16 layout."""
import http.server
import importlib.util
import json
import math
import threading
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location("hf_reference_logits", SCRIPTS / "hf_reference_logits.py")
hrl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hrl)

TOKENS = [5, 9, 2, 7]
# The reference's view: positions predict tokens 9, 2, 7.
REF = [{"next": 9, "next_logprob": -0.5, "top": [[9, -0.5], [3, -1.5]]},
       {"next": 2, "next_logprob": -2.0, "top": [[4, -0.2], [2, -2.0]]},
       {"next": 7, "next_logprob": -0.1, "top": [[7, -0.1], [1, -3.0]]}]


def as_vllm(positions, shift=0.0):
    """vLLM's prompt_logprobs for TOKENS from positions in the reference's format (JSON keys are strings; the actual
    token is present whatever its rank)."""
    out = [None]
    for p in positions:
        entry = {str(k): {"logprob": lp + shift, "rank": r, "decoded_token": "x"} for r, (k, lp) in enumerate(p["top"], 1)}
        if str(p["next"]) not in entry:
            entry[str(p["next"])] = {"logprob": p["next_logprob"] + shift, "rank": 99, "decoded_token": "x"}
        out.append(entry)
    return out


def test_vllm_positions_round_trip():
    assert hrl.vllm_positions(as_vllm(REF), TOKENS, top_k=2) == REF


def test_vllm_positions_keeps_only_top_k_and_the_actual_token():
    raw = as_vllm(REF)
    raw[2]["8"] = {"logprob": -0.9, "rank": 3, "decoded_token": "y"}  # rank 3 > top_k=2: not in the top list
    got = hrl.vllm_positions(raw, TOKENS, top_k=2)
    assert got[1]["top"] == [[4, -0.2], [2, -2.0]] and got[1]["next_logprob"] == -2.0


def test_vllm_positions_rejects_a_misaligned_list():
    with pytest.raises(ValueError):
        hrl.vllm_positions(as_vllm(REF)[1:], TOKENS, top_k=2)


def test_compare_identical_runs():
    r = hrl.compare(REF, REF)
    assert r["top1_agree"] == 1.0 and r["next_max"] == 0.0 and r["topk_max"] == 0.0
    assert r["positions"] == 3 and r["topk_pairs"] == 6 and r["top1_disagree_at"] == []


def test_compare_counts_a_top1_flip_and_logprob_deltas():
    other = json.loads(json.dumps(REF))
    other[1]["top"] = [[2, -0.25], [4, -0.3]]  # argmax flips from 4 to 2
    other[1]["next_logprob"] = -0.25
    other[2]["next_logprob"] = -0.15
    other[2]["top"] = [[7, -0.15], [6, -2.5]]  # token 1 dropped out of the top-k
    r = hrl.compare(REF, other)
    assert r["top1_agree"] == pytest.approx(2 / 3) and r["top1_disagree_at"] == [1]
    assert r["next_max"] == pytest.approx(1.75) and r["next_mean"] == pytest.approx((0 + 1.75 + 0.05) / 3)
    # shared top-k tokens: position 0 both, position 1 both (4 and 2), position 2 only token 7 (1 is not in theirs)
    assert r["topk_pairs"] == 5 and r["topk_max"] == pytest.approx(1.75)


def test_compare_refuses_different_tokens():
    other = json.loads(json.dumps(REF))
    other[0]["next"] = 1
    with pytest.raises(ValueError):
        hrl.compare(REF, other)


def test_overall_weights_by_positions():
    a = {"positions": 1, "top1_agree": 0.0, "next_mean": 1.0, "next_max": 1.0, "topk_mean": 1.0, "topk_max": 1.0,
         "topk_pairs": 1}
    b = {"positions": 3, "top1_agree": 1.0, "next_mean": 0.0, "next_max": 0.5, "topk_mean": math.nan,
         "topk_max": math.nan, "topk_pairs": 0}
    o = hrl.overall([a, b])
    assert o["positions"] == 4 and o["top1_agree"] == 0.75 and o["next_mean"] == 0.25 and o["next_max"] == 1.0
    assert o["topk_mean"] == 1.0 and o["topk_pairs"] == 1


class StubVLLM(http.server.BaseHTTPRequestHandler):
    """/v1/models and /v1/completions with prompt_logprobs: the reference shifted by 0.01."""
    requests: list = []

    def log_message(self, *args):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"data": [{"id": "ergo"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        StubVLLM.requests.append(req)
        assert req["prompt"] == TOKENS and req["prompt_logprobs"] == 2 and req["model"] == "ergo"
        self._send({"choices": [{"text": "", "prompt_logprobs": as_vllm(REF, shift=0.01)}]})


def test_cli_compares_a_reference_with_an_endpoint(tmp_path, capsys):
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"meta": {"top_k": 2}, "prompts": [{"text": "t", "token_ids": TOKENS, "reference": REF}]}))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StubVLLM)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        out = tmp_path / "cmp.json"
        url = f"http://127.0.0.1:{server.server_address[1]}"
        assert hrl.main(["--reference", str(ref), "--endpoint", url, "--out", str(out)]) == 0
    finally:
        server.shutdown()
    data = json.loads(out.read_text())
    assert data["meta"]["served_model"] == "ergo" and len(StubVLLM.requests) == 1
    assert data["overall"]["top1_agree"] == 1.0
    assert data["overall"]["next_mean"] == pytest.approx(0.01) and data["overall"]["next_max"] == pytest.approx(0.01)
    assert data["prompts"][0]["vllm"][0]["next_logprob"] == pytest.approx(-0.49)
    assert "ALL" in capsys.readouterr().out


class NaNForOne(StubVLLM):
    """vLLM's answer to a NaN logprob (job 9159870) for the prompt starting with token 99; the reference otherwise."""

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if req["prompt"][0] == 99:
            body = json.dumps({"error": {"message": "Out of range float values are not JSON compliant: nan",
                                         "type": "BadRequestError", "param": None, "code": 400}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        self._send({"choices": [{"text": "", "prompt_logprobs": as_vllm(REF)}]})


def test_cli_reports_a_failed_request_per_prompt(tmp_path, capsys):
    """One prompt's request fails: its row says why, the others are still compared, and the exit status is 1."""
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"meta": {"top_k": 2}, "prompts": [
        {"text": "ok", "token_ids": TOKENS, "reference": REF},
        {"text": "nan", "token_ids": [99] + TOKENS[1:], "reference": REF}]}))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), NaNForOne)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        out = tmp_path / "cmp.json"
        rc = hrl.main(["--reference", str(ref), "--endpoint", f"http://127.0.0.1:{server.server_address[1]}",
                       "--out", str(out)])
    finally:
        server.shutdown()
    assert rc == 1
    data = json.loads(out.read_text())
    ok, nan = data["prompts"]
    assert ok["comparison"]["top1_agree"] == 1.0 and "vllm_error" not in ok
    assert nan["vllm_error"] == "HTTP 400: Out of range float values are not JSON compliant: nan"
    assert "comparison" not in nan and data["overall"]["positions"] == 3
    printed = capsys.readouterr().out
    assert "ERROR HTTP 400: Out of range float values" in printed and "ALL" in printed
    assert "1 of 2 requests failed" in printed


# ---- the reference step on CPU (transformers >= 5.26.0) -------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("transformers.models.ergo.modeling_ergo", reason="needs transformers >= 5.26.0 (Ergo)")
    import tiny_ergo

    return tiny_ergo.build(tmp_path_factory.mktemp("tiny_ergo_hrl"))


def from_pretrained(model_dir):
    import torch
    from transformers import ErgoForCausalLM

    return ErgoForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, use_kernels=False,
                                           experts_implementation="eager").eval()


def test_reference_layers_have_from_pretrained_dtypes(tiny):
    """build_layer's modules have the dtypes from_pretrained(dtype=bfloat16) gives (FP32 norms, gates, router)."""
    import torch

    model = from_pretrained(tiny["bf16"])
    config = model.config
    ckpt = hrl.Checkpoint(str(tiny["mxfp4"]))
    for i in (0, 1, 3):
        mine = hrl.build_layer(ckpt, config, i, torch.device("cpu"))
        theirs = model.model.layers[i]
        assert {k: v.dtype for k, v in mine.state_dict().items()} == \
            {k: v.dtype for k, v in theirs.state_dict().items()}
        for k, v in theirs.state_dict().items():
            assert torch.equal(mine.state_dict()[k], v), (i, k)


def test_reference_step_matches_from_pretrained(tiny):
    """Layer by layer from the MXFP4 checkpoint == HF's whole model from the BF16 one, to the last bit."""
    import torch

    ids = torch.randint(0, tiny["config"]["vocab_size"], (24,), generator=torch.Generator().manual_seed(3)).tolist()
    mine = hrl.hf_reference(str(tiny["mxfp4"]), [ids, ids[:9]], device="cpu", top_k=5, log=lambda *a: None)
    model = from_pretrained(tiny["bf16"])
    for got, prompt in zip(mine, [ids, ids[:9]]):
        with torch.no_grad():
            logprobs = torch.log_softmax(model(torch.tensor([prompt])).logits[0].float(), dim=-1)
        assert got == hrl._positions(prompt, logprobs, 5)


def test_cli_reference_step_then_comparison(tiny, tmp_path):
    """The node workflow on CPU: step 1 writes the reference, step 2 compares it with an endpoint (here serving the
    reference's own numbers, so everything agrees exactly)."""
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps([{"token_ids": [3, 17, 42, 5, 99, 7]}, {"token_ids": [11, 12, 13]}]))
    ref = tmp_path / "ref.json"
    assert hrl.main(["--model", str(tiny["mxfp4"]), "--device", "cpu", "--prompts", str(prompts),
                     "--long-prompt-tokens", "0", "--top-k", "3", "--out", str(ref)]) == 0
    data = json.loads(ref.read_text())
    assert data["meta"]["top_k"] == 3 and [len(p["reference"]) for p in data["prompts"]] == [5, 2]

    class Echo(StubVLLM):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            p = next(p for p in data["prompts"] if p["token_ids"] == req["prompt"])
            self._send({"choices": [{"text": "", "prompt_logprobs": as_vllm(p["reference"])}]})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Echo)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        out = tmp_path / "cmp.json"
        assert hrl.main(["--reference", str(ref), "--endpoint", f"http://127.0.0.1:{server.server_address[1]}",
                         "--out", str(out)]) == 0
    finally:
        server.shutdown()
    o = json.loads(out.read_text())["overall"]
    assert o["positions"] == 7 and o["top1_agree"] == 1.0 and o["next_max"] == 0.0 and o["topk_max"] == 0.0
