"""Strict thinking (vllm_ergo_xpu/strict_thinking.py): the mask on synthetic logits and token histories, through
vLLM 0.26's V1 logits-processor interface, then in vLLM's own persistent batch and sampler on CPU, and how the
plugin turns it on. While a request reasons (its prompt ends with <ctrl1>, until it samples <ctrl2>), every special
id but <ctrl2> is masked, and <ctrl2> too while the block is empty."""
import random
import types

import pytest

pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
import torch
from conftest import MODEL, ids_of, need_model_file

PLACEHOLDER = -1


@pytest.fixture(autouse=True)
def _unpinned(monkeypatch):
    """Everything here runs on CPU. vLLM sees an XPU platform on a login node but no device, so it would pin host
    memory, which fails there."""
    import importlib

    for name in ("vllm.utils.torch_utils", "vllm.v1.worker.gpu_input_batch", "vllm.v1.sample.sampler"):
        module = importlib.import_module(name)
        if hasattr(module, "PIN_MEMORY"):
            monkeypatch.setattr(module, "PIN_MEMORY", False)


@pytest.fixture(scope="module")
def make(ergo):
    """A new processor, on CPU, built as the model runner builds it (from the model config)."""
    import vllm_ergo_xpu
    from vllm_ergo_xpu.strict_thinking import ErgoStrictThinkingLogitsProcessor

    need_model_file("tokenizer.model")
    vllm_ergo_xpu.register()
    model_config = types.SimpleNamespace(skip_tokenizer_init=False, hf_config=None, tokenizer=MODEL,
                                         runner_type="generate", tokenizer_mode="ergo", tokenizer_revision=None,
                                         trust_remote_code=False)
    return lambda: ErgoStrictThinkingLogitsProcessor(types.SimpleNamespace(model_config=model_config),
                                                     torch.device("cpu"), False)


def _update(proc, size, added=(), removed=(), moved=()):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.sample.logits_processor import BatchUpdate

    proc.update_state(BatchUpdate(batch_size=size, removed=list(removed), moved=list(moved),
                                  added=[(i, SamplingParams(), prompt, out) for i, prompt, out in added]))


def _masked(proc, rows, vocab):
    """{row: masked ids} after apply() on zero logits."""
    logits = proc.apply(torch.zeros(rows, vocab))
    return {r: set(torch.nonzero(torch.isinf(logits[r])).flatten().tolist()) for r in range(rows)}


def test_a_reasoning_row_may_close_only_after_a_token_and_only_with_ctrl2(ergo, make):
    proc, c = make(), ergo.control_ids
    special, end = set(ergo.all_special_ids), c["<ctrl2>"]
    thinking, closed, embeds = [5, c["<ctrl0>"], c["<ctrl1>"]], [5, c["<ctrl1>"], c["<ctrl2>"]], None
    out = [[], [], []]
    _update(proc, 3, added=[(0, thinking, out[0]), (1, closed, out[1]), (2, embeds, out[2])])
    assert _masked(proc, 3, len(ergo)) == {0: special, 1: set(), 2: set()}   # an empty block can't close
    out[0].append(ids_of(ergo, "ok")[0])
    assert _masked(proc, 3, len(ergo))[0] == special - {end}
    out[0].append(end)
    assert _masked(proc, 3, len(ergo))[0] == set() and not proc.blocks   # <ctrl3> may follow <ctrl2> at once


def test_the_close_is_read_once_async_scheduling_fills_it_in(ergo, make):
    """With async scheduling, update_state sees a placeholder for the last sampled id; vLLM fills it in just
    before sampling, and the step right after <ctrl2> must not be masked."""
    proc, c = make(), ergo.control_ids
    out = [ids_of(ergo, "ok")[0]]
    _update(proc, 1, added=[(0, [c["<ctrl1>"]], out)])
    out.append(PLACEHOLDER)
    _update(proc, 1)
    assert _masked(proc, 1, len(ergo))[0]          # not read yet: still reasoning
    out[-1] = c["<ctrl2>"]                         # what update_async_output_token_ids does, in place
    assert _masked(proc, 1, len(ergo))[0] == set()


def test_a_resumed_request_whose_output_closed_the_block_is_not_masked(ergo, make):
    proc, c = make(), ergo.control_ids
    _update(proc, 2, added=[(0, [c["<ctrl1>"]], ids_of(ergo, "ok", 2, "a")), (1, [c["<ctrl1>"]], ids_of(ergo, "ok"))])
    masked = _masked(proc, 2, len(ergo))
    assert masked[0] == set() and masked[1] == set(ergo.all_special_ids) - {c["<ctrl2>"]}


def test_rows_follow_the_batch_through_removes_moves_and_swaps(ergo, make):
    from vllm.v1.sample.logits_processor.interface import MoveDirectionality

    proc, c = make(), ergo.control_ids
    text = ids_of(ergo, "ok")[0]
    _update(proc, 3, added=[(0, [c["<ctrl1>"]], [text]), (1, [c["<ctrl2>"]], [text]), (2, [c["<ctrl1>"]], [])])
    assert {r for r, ids in _masked(proc, 3, len(ergo)).items() if ids} == {0, 2}
    _update(proc, 2, removed=[0], moved=[(2, 0, MoveDirectionality.UNIDIRECTIONAL)])   # vLLM condenses the batch
    masked = _masked(proc, 2, len(ergo))
    assert masked[0] == set(ergo.all_special_ids) and masked[1] == set()   # the empty block, now row 0
    _update(proc, 2, moved=[(0, 1, MoveDirectionality.SWAP)])
    assert {r for r, ids in _masked(proc, 2, len(ergo)).items() if ids} == {1}


def test_many_requests_in_one_batch_match_the_rule(ergo, make):
    """64 rows, each thinking or not, empty or not, closed or not: the mask is the rule, row by row."""
    proc, c = make(), ergo.control_ids
    special, end, rng = set(ergo.all_special_ids), c["<ctrl2>"], random.Random(0)
    rows = []
    for i in range(64):
        prompt = [5, c["<ctrl1>"]] if rng.random() < 0.7 else [5, c["<ctrl1>"], end]
        out = rng.choice([[], ids_of(ergo, "a b"), ids_of(ergo, "a", 2, "b")])
        rows.append((i, prompt, out))
    _update(proc, 64, added=rows)
    masked = _masked(proc, 64, len(ergo))
    for i, prompt, out in rows:
        want = set() if prompt[-1] != c["<ctrl1>"] or end in out else special if not out else special - {end}
        assert masked[i] == want, (i, prompt, out)


def test_apply_costs_nothing_without_an_open_block_and_rebuilds_only_on_change(ergo, make):
    proc, c = make(), ergo.control_ids
    logits = torch.zeros(2, len(ergo))
    assert proc.apply(logits) is logits and not torch.isinf(logits).any()
    out = [ids_of(ergo, "ok")[0]]
    _update(proc, 1, added=[(0, [c["<ctrl1>"]], out)])
    proc.apply(torch.zeros(1, len(ergo)))
    index = proc._index
    out.append(ids_of(ergo, "x")[0])
    proc.apply(torch.zeros(1, len(ergo)))
    assert proc._index is index   # same rows: the index tensors are reused
    assert not proc.is_argmax_invariant()


@pytest.fixture
def batch(ergo, make):
    """vLLM's persistent batch (InputBatch) on CPU, with the processor as its only logits processor."""
    from vllm.v1.sample.logits_processor.state import LogitsProcessors
    from vllm.v1.worker.gpu_input_batch import InputBatch

    return InputBatch(max_num_reqs=4, max_model_len=64, max_num_batched_tokens=64, device=torch.device("cpu"),
                      vocab_size=len(ergo), block_sizes=[16], kernel_block_sizes=[16], max_num_blocks_per_req=[4],
                      logitsprocs=LogitsProcessors([make()]), logitsprocs_need_output_token_ids=True)


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_vllm_s_batch_and_sampler_apply_it(ergo, batch, async_scheduling):
    """A model that wants to end the turn at once, else open a call, else close reasoning, else write text. With
    thinking on it writes a token, closes reasoning with <ctrl2>, then may end; with thinking off it ends at once."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.sample.sampler import Sampler
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

    c, text = ergo.control_ids, ids_of(ergo, "ok")[0]
    reqs = [CachedRequestState(req_id=rid, prompt_token_ids=prompt, mm_features=[], generator=None,
                               sampling_params=SamplingParams(temperature=0.0), block_ids=([0],),
                               num_computed_tokens=0, output_token_ids=[])
            for rid, prompt in (("on", [5, c["<ctrl0>"], c["<ctrl1>"]]), ("off", [5, c["<ctrl1>"], c["<ctrl2>"]]))]
    for req in reqs:
        batch.add_request(req)
    batch.refresh_metadata()
    wants, sampler, sampled = [c["<ctrl100>"], c["<ctrl3>"], c["<ctrl2>"], text], Sampler(), []
    for _ in range(3):
        logits = torch.full((2, len(ergo)), -10.0)
        for rank, token in enumerate(wants):
            logits[:, token] = 10.0 - rank
        step = sampler(logits, batch.sampling_metadata).sampled_token_ids[:, 0].tolist()
        sampled.append(step)
        for req, token in zip(reqs, step):
            req.output_token_ids.append(PLACEHOLDER if async_scheduling else token)
        batch.refresh_metadata()
        if async_scheduling:   # what InputBatch.update_async_output_token_ids does before sampling
            for req, token in zip(reqs, step):
                req.output_token_ids[-1] = token
    assert [on for on, _ in sampled] == [text, c["<ctrl2>"], c["<ctrl100>"]]
    assert [off for _, off in sampled] == [c["<ctrl100>"]] * 3


def _hook():
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    import vllm_ergo_xpu

    vllm_ergo_xpu.register()
    return MODELS_CONFIG_MAP["ErgoForCausalLM"]


@pytest.mark.parametrize("env, mode, skip, before, after", [
    (None, "auto", False, None, ["fqcn"]),                       # on by default, as upstream
    ("1", "ergo", False, ["x:Y"], ["x:Y", "fqcn"]),              # after the user's own
    ("1", "ergo", False, ["fqcn"], ["fqcn"]),                    # once
    ("0", "auto", False, None, None),                            # ERGO_STRICT_THINKING=0
    ("1", "auto", True, None, None),                             # skip_tokenizer_init: no tokenizer to read
    ("1", "hf", False, None, None),                              # not the Ergo tokenizer
])
def test_the_plugin_adds_it_to_the_model_config(monkeypatch, env, mode, skip, before, after):
    from vllm_ergo_xpu.strict_thinking import FQCN

    if env is None:
        monkeypatch.delenv("ERGO_STRICT_THINKING", raising=False)
    else:
        monkeypatch.setenv("ERGO_STRICT_THINKING", env)
    fq = (lambda xs: None if xs is None else [FQCN if x == "fqcn" else x for x in xs])
    model_config = types.SimpleNamespace(tokenizer_mode=mode, skip_tokenizer_init=skip, logits_processors=fq(before))
    _hook().verify_and_update_model_config(model_config)
    assert model_config.logits_processors == fq(after)


@pytest.mark.parametrize("speculative, v2, kept", [(None, False, True), (object(), False, False), (None, True, False)])
def test_it_is_left_out_where_vllm_0_26_would_not_run_it(speculative, v2, kept):
    from vllm_ergo_xpu.strict_thinking import FQCN

    model_config = types.SimpleNamespace(logits_processors=[FQCN])
    _hook().verify_and_update_config(types.SimpleNamespace(model_config=model_config, speculative_config=speculative,
                                                           use_v2_model_runner=v2))
    assert model_config.logits_processors == ([FQCN] if kept else None)
