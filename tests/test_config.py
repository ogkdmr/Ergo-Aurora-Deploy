"""ErgoConfig (config.py): parsing the checkpoint's config.json, and the layer layout it implies."""
import json
import math
import os

import pytest

pytest.importorskip("transformers")
from transformers import AutoConfig

from vllm_ergo_xpu.config import ErgoConfig

MODEL = os.environ.get("MODEL", "/lus/flare/projects/ModCon/ogokdemir/models/Ergo")
# config.json of the released checkpoint (Amazon-FMR/Ergo).
CONFIG_JSON = {
    "architectures": ["ErgoForCausalLM"], "bos_token_id": 2, "eos_token_id": 1,
    "first_dense_intermediate_size": 32768, "global_attention_every_n_layers": 4,
    "global_attention_scale": None, "head_dim": 128, "hidden_size": 8192, "intermediate_size": 4096,
    "local_attention_window": 512, "max_position_embeddings": 1048576, "model_flavor": "55b",
    "model_type": "ergo", "moe_expert_output_rms_norm": True, "moe_intermediate_size": 4096,
    "moe_latent_size": 0, "moe_load_balance_strategy": "deepseek",
    "moe_routed_scaling_factor": 2.8284271247461903, "moe_routing_method": "sigmoid_topk",
    "num_attention_heads": 64, "num_dense_blocks": 1, "num_experts": 256, "num_experts_per_tok": 8,
    "num_hidden_layers": 64, "num_key_value_heads": 8, "pad_token_id": 0,
    "quantization_config": {"quant_method": "mxfp4"}, "rms_norm_eps": 1e-12, "rope_theta": 1000000.0,
    "shared_intermediate_size": 8192, "source_tp_size": 1, "tie_word_embeddings": False,
    "torch_dtype": "bfloat16", "vocab_size": 262144}


@pytest.fixture
def config(tmp_path):
    """Loaded as vLLM loads it: AutoConfig on a checkpoint directory, after register()'s registration."""
    AutoConfig.register("ergo", ErgoConfig, exist_ok=True)
    (tmp_path / "config.json").write_text(json.dumps(CONFIG_JSON))
    return AutoConfig.from_pretrained(tmp_path)


def test_parses_checkpoint_config(config):
    assert isinstance(config, ErgoConfig)
    assert (config.hidden_size, config.num_hidden_layers, config.vocab_size) == (8192, 64, 262144)
    assert (config.num_attention_heads, config.num_key_value_heads, config.head_dim) == (64, 8, 128)
    assert (config.num_experts, config.num_experts_per_tok, config.moe_intermediate_size) == (256, 8, 4096)
    assert config.moe_routed_scaling_factor == pytest.approx(2 * math.sqrt(2))
    assert (config.rope_theta, config.local_attention_window, config.rms_norm_eps) == (1e6, 512, 1e-12)
    assert config.global_attention_scale is None and config.tie_word_embeddings is False
    # Keys ErgoConfig doesn't name are kept: vLLM reads quantization_config to pick MXFP4.
    assert config.quantization_config == {"quant_method": "mxfp4"}
    assert config.moe_routing_method == "sigmoid_topk"


def test_layer_layout(config):
    """Every 4th layer is global (NoPE, full attention), the others local; layer 0 is dense, 1-63 MoE."""
    layers = range(config.num_hidden_layers)
    assert [i for i in layers if not config.is_local_layer(i)] == list(range(3, 64, 4))
    assert [i for i in layers if not config.is_moe_layer(i)] == [0]


def test_config_json_above_matches_the_checkpoint():
    """Every field copied above has the checkpoint's value. A checkpoint may add fields of its own."""
    path = os.path.join(MODEL, "config.json")
    if not os.path.isfile(path):
        pytest.skip(f"needs {path}")
    with open(path) as f:
        checkpoint = json.load(f)
    assert {key: checkpoint.get(key, "<missing>") for key in CONFIG_JSON} == CONFIG_JSON
