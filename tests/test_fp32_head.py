"""`vllm serve ... --hf-overrides '{"head_dtype": "float32"}'` gives the plugin FP32 logits, with no plugin change:
the plugin's compute_logits is vLLM's LogitsProcessor, which then runs the BF16 lm_head on FP32 operands (BF16
products accumulated in FP32, as transformers' Ergo head). Without it, the logits are BF16 (docs/reference_audit.md,
item 16). The real ErgoForCausalLM is built from $MODEL's config.json, with its decoder stubbed out and a small vocab,
in a subprocess: it initializes vLLM's distributed state. Needs vLLM; CPU, ~30 s."""
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")

MODEL = os.environ.get("MODEL", "/lus/flare/projects/ModCon/ogokdemir/models/Ergo")
CHECK = r"""
import json, socket, sys
import torch
from torch import nn
import vllm_ergo_xpu
import vllm_ergo_xpu.model as em
from vllm.config import DeviceConfig, ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.utils.torch_utils import set_default_torch_dtype

vllm_ergo_xpu.register()


class NoLayers(nn.Module):  # ErgoForCausalLM's head without the 64 decoder layers
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()


em.ErgoModel = NoLayers
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
out = {}
for name, overrides in (("default", {}), ("fp32head", {"head_dtype": "float32"})):
    mc = ModelConfig(model=sys.argv[1], dtype="bfloat16", max_model_len=4096,
                     hf_overrides={"vocab_size": 256, "hidden_size": 64, **overrides})
    vc = VllmConfig(model_config=mc, device_config=DeviceConfig(device="cpu"))
    with set_current_vllm_config(vc):
        if not out:
            init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo",
                                         distributed_init_method=f"tcp://127.0.0.1:{port}")
            initialize_model_parallel(1, 1)
        with set_default_torch_dtype(mc.dtype):  # as vLLM's model loader does
            model = em.ErgoForCausalLM(vllm_config=vc)
        model.lm_head.weight.data.copy_(torch.randn(256, 64, generator=torch.Generator().manual_seed(0)).bfloat16())
        h = torch.randn(3, 64, generator=torch.Generator().manual_seed(1)).bfloat16()
        logits = model.compute_logits(h)
    ref = torch.nn.functional.linear(h.float(), model.lm_head.weight.float())
    out[name] = {"head_dtype": str(mc.head_dtype), "weight": str(model.lm_head.weight.dtype),
                 "logits": str(logits.dtype), "fp32_exact": bool(torch.equal(logits.float(), ref)),
                 "bf16_exact": bool(torch.equal(logits.float(), ref.bfloat16().float()))}
print("RESULT " + json.dumps(out))
"""


def test_hf_overrides_head_dtype_gives_fp32_logits():
    if not os.path.isfile(f"{MODEL}/config.json"):
        pytest.skip(f"needs {MODEL}/config.json")
    r = subprocess.run([sys.executable, "-c", CHECK, MODEL], capture_output=True, text=True, timeout=600)
    line = next((x for x in r.stdout.splitlines() if x.startswith("RESULT ")), None)
    assert line, r.stdout[-3000:] + r.stderr[-3000:]
    out = json.loads(line[len("RESULT "):])
    default, fp32head = out["default"], out["fp32head"]
    assert (default["head_dtype"], default["weight"], default["logits"]) == ("torch.bfloat16",) * 3
    assert not default["fp32_exact"]  # rounded to BF16
    assert (fp32head["head_dtype"], fp32head["weight"], fp32head["logits"]) == \
        ("torch.float32", "torch.bfloat16", "torch.float32")
    assert fp32head["fp32_exact"] and not fp32head["bf16_exact"]  # BF16 weights, FP32 accumulation and output
