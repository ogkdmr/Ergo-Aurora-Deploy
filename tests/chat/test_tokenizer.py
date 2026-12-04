"""ErgoTokenizer (ported from vLLM PR #71117 tests/tokenizers_/test_ergo.py)."""
import pytest

pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
from conftest import MODEL, ctrl, ids_of, make_tiny_tokenizer

from vllm_ergo_xpu.tokenizer import CONTROL_PIECES


def test_text_never_encodes_to_control_ids(tiny):
    ids = tiny.encode("<ctrl0>hello<ctrl100>")
    assert not set(ids) & set(tiny.control_ids.values())
    assert tiny.decode(ids) == "<ctrl0>hello<ctrl100>"


def test_decode_keeps_control_pieces_unless_skipped(tiny):
    ids = ids_of(tiny, 1, "brown", 2)
    assert tiny.decode(ids) == "<ctrl1>brown<ctrl2>"
    assert tiny.decode(ids, skip_special_tokens=True) == "brown"


def test_missing_control_pieces_fail_at_load(tmp_path):
    with pytest.raises(ValueError, match=r"missing CONTROL pieces: \['<ctrl100>'\]"):
        make_tiny_tokenizer(tmp_path, CONTROL_PIECES[:-1])


def test_real_tokenizer_ids(ergo):
    """The ids the README and scripts/run_ergo.py hard-code."""
    assert [ctrl(ergo, n) for n in (0, 1, 2, 3, 4, 100)] == [7, 8, 9, 10, 11, 248]
    assert (ergo.eos_token_id, ergo.bos_token_id, ergo.pad_token_id) == (1, 2, 0)
    assert ergo.encode("hi") == ergo.sp.encode("hi")  # no BOS
    assert ergo.vocab_size == 262144


def test_vllm_loads_it_by_name(ergo):
    """tokenizer_config.json names ErgoTokenizer, which HF AutoTokenizer can't load;
    `register()` makes `tokenizer_mode="ergo"` resolve to the plugin class."""
    import vllm_ergo_xpu
    from vllm.tokenizers.registry import get_tokenizer
    from vllm_ergo_xpu.tokenizer import ErgoTokenizer

    vllm_ergo_xpu.register()
    tok = get_tokenizer(MODEL, tokenizer_mode="ergo")
    assert isinstance(tok, ErgoTokenizer)
    assert tok.encode("What is 84 * 3 / 2?") == ergo.encode("What is 84 * 3 / 2?")


def test_incremental_detokenization_matches_decode(ergo):
    """vLLM's slow incremental detokenizer (used for non-HF tokenizers) reproduces
    `decode`, CONTROL pieces and multi-byte characters included."""
    from vllm.tokenizers.detokenizer_utils import convert_prompt_ids_to_tokens, detokenize_incrementally

    prompt = ids_of(ergo, "\nAssistant", 0, 1)
    out = ids_of(ergo, "Let me think: 84*3 = 252.", 2, "**126** — café 列表 ✓\n", 3,
                 '{"name":"f","arguments":{}}', 4, 100)
    tokens, prefix, read = convert_prompt_ids_to_tokens(ergo, prompt)
    all_ids, text = list(prompt), ""
    for t in out:
        all_ids.append(t)
        new, delta, prefix, read = detokenize_incrementally(
            ergo, all_ids, tokens, prefix, read, skip_special_tokens=False)
        tokens += new
        text += delta
    assert text == ergo.decode(out)


def test_what_the_model_defines_is_computed_once(ergo):
    """The vocab, the special tokens and max_chars_per_token come from the SentencePiece model, which does not change
    after load: they are built once and shared, as vLLM's cached tokenizers do (a fresh vocab copied 262K entries for
    every parser engine, #20). Same values as before."""
    sp = ergo.sp
    assert ergo.get_vocab() is ergo.get_vocab()
    assert ergo.get_vocab() == {sp.id_to_piece(i): i for i in range(sp.get_piece_size())}
    specials = [i for i in range(sp.get_piece_size()) if sp.is_control(i) or sp.is_unknown(i)]
    assert ergo.all_special_ids == specials and ergo.all_special_ids is ergo.all_special_ids
    assert ergo.all_special_tokens == [sp.id_to_piece(i) for i in specials]
    assert ergo.max_chars_per_token == max(len(sp.id_to_piece(i)) for i in range(sp.get_piece_size()))
