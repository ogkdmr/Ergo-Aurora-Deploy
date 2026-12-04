"""`LLM.chat` on Ergo without `skip_tokenizer_init`, through vLLM's own code up to the
engine core: config -> tokenizer_mode "ergo" -> ErgoRenderer -> InputProcessor. Needs only
config.json, generation_config.json and tokenizer.model from $MODEL (no weights, no XPU)."""
import pytest

pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
from conftest import MODEL, ids_of, need_model_file

from test_renderer import _run_ergo


class _CapturingEngine:
    """Stands in for LLMEngine: runs the real InputProcessor and keeps the requests."""

    def __init__(self, input_processor):
        self.input_processor = input_processor
        self.requests = []

    def add_request(self, request_id, prompt, params, lora_request=None, priority=0):
        self.requests.append(self.input_processor.process_inputs(request_id, prompt, params, ("generate",)))
        return request_id

    def has_unfinished_requests(self):
        return False


@pytest.fixture(scope="module")
def llm():
    for name in ("config.json", "generation_config.json", "tokenizer.model"):
        need_model_file(name)
    import vllm_ergo_xpu
    from vllm import LLM
    from vllm.config import DeviceConfig, ModelConfig, VllmConfig
    from vllm.renderers.registry import renderer_from_config
    from vllm.utils.counter import Counter
    from vllm.v1.engine.input_processor import InputProcessor

    vllm_ergo_xpu.register()  # what vLLM's plugin loader calls in every process
    model_config = ModelConfig(model=MODEL, dtype="bfloat16", max_model_len=16384)
    vllm_config = VllmConfig(model_config=model_config, device_config=DeviceConfig(device="cpu"))
    llm = object.__new__(LLM)  # LLM.__init__ would start the engine; set what LLM.chat uses
    llm.model_config = model_config
    llm.renderer = renderer_from_config(vllm_config)
    llm.request_counter = Counter()
    llm.llm_engine = _CapturingEngine(InputProcessor(vllm_config, llm.renderer))
    return llm


def _chat(llm, messages, **kwargs):
    from vllm import SamplingParams

    engine = llm.llm_engine
    engine.requests.clear()
    llm.chat(messages, SamplingParams(max_tokens=16, skip_special_tokens=False), use_tqdm=False, **kwargs)
    return engine.requests


def test_ergo_mode_is_picked_from_the_architecture(llm):
    from vllm_ergo_xpu.renderer import ErgoRenderer
    from vllm_ergo_xpu.tokenizer import ErgoTokenizer

    assert llm.model_config.tokenizer_mode == "ergo"
    assert not llm.model_config.skip_tokenizer_init
    assert isinstance(llm.renderer, ErgoRenderer)
    assert isinstance(llm.renderer.tokenizer, ErgoTokenizer)


def test_chat_prompt_ids_match_run_ergo(llm):
    run_ergo = _run_ergo()
    conversations = [[{"role": "user", "content": p}] for p in run_ergo.PROMPTS]
    requests = _chat(llm, conversations)
    assert [r.prompt_token_ids for r in requests] == [run_ergo.chat_ids(p) for p in run_ergo.PROMPTS]
    # Stops on <ctrl100> (the renderer's EOS) and <eos> (generation_config.json).
    assert all(r.sampling_params._all_stop_token_ids == {1, 248} for r in requests)


def test_chat_template_kwargs_and_tools_reach_the_renderer(llm):
    from vllm_ergo_xpu.renderer import encode_ergo_messages

    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    messages = [{"role": "user", "content": "hi"}]
    (req,) = _chat(llm, messages, tools=tools, chat_template_kwargs={"enable_thinking": False})
    tok = llm.renderer.tokenizer
    assert req.prompt_token_ids == encode_ergo_messages(messages, tok, tools=tools, thinking=False)
    assert req.prompt_token_ids[-3:] == [7, 8, 9]


def test_output_detokenizes_and_parses(llm):
    """The engine's detokenizer keeps CONTROL pieces with skip_special_tokens=False, and the
    `ergo` parser splits them."""
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.v1.engine.detokenizer import IncrementalDetokenizer
    from vllm_ergo_xpu.parser import ErgoParser

    (req,) = _chat(llm, [{"role": "user", "content": "What is 84 * 3 / 2?"}])
    tok = llm.renderer.tokenizer
    out = ids_of(tok, "84*3 = 252, and 252/2 = 126.", 2, "**126**")
    detok = IncrementalDetokenizer.from_new_request(tok, req)
    detok.update(out, False)
    text = detok.get_next_output_text(True, False)
    assert text == "84*3 = 252, and 252/2 = 126.<ctrl2>**126**"
    request = ChatCompletionRequest(model="ergo", messages=[{"role": "user", "content": "x"}])
    reasoning, content, calls = ErgoParser(tok).parse(text, request, model_output_token_ids=out)
    assert (reasoning, content, calls) == ("84*3 = 252, and 252/2 = 126.", "**126**", None)


def test_strict_thinking_is_configured_as_upstream_serves_ergo(llm):
    """The model config lists strict thinking (the other tests' requests went through the real InputProcessor, which
    validates every request against it), and the model runner can build it from that config."""
    import types

    import torch

    from vllm_ergo_xpu.strict_thinking import FQCN, ErgoStrictThinkingLogitsProcessor

    assert llm.model_config.logits_processors == [FQCN]
    proc = ErgoStrictThinkingLogitsProcessor(types.SimpleNamespace(model_config=llm.model_config),
                                             torch.device("cpu"), False)
    assert (proc.start_id, proc.end_id) == (8, 9) and 9 not in proc.masked_ids
    assert {1, 7, 8, 10, 11, 248} <= set(proc.masked_ids)   # <eos>, <ctrl0>, <ctrl1>, <ctrl3>, <ctrl4>, <ctrl100>
