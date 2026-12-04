"""Ground truth for our reading of the MXFP4 layout: Amazon's own BF16 weights (Amazon-FMR/Ergo-bf16), re-quantized,
must give the MXFP4 checkpoint's bytes exactly. Opt-in, as it downloads ~14 MB over HTTP range requests:
    ERGO_BF16_RELEASE=1 PYTHONPATH=plugin ~/.venvs/ergo-ref/bin/python -m pytest tests/reference/test_mxfp4_vs_bf16_release.py

test_mxfp4_dequant.py shows that HF's dequantization and ours agree, but both are fed our reading of the layout
([E, out, in/2] codes along `in`, low nibble first, E8M0 bias 127). Here the reading is checked against the source of
the checkpoint. The MXFP4 release was made from the BF16 one by SGLang's `quantize_ergo_checkpoint.py` (PR #54467):
experts [E, in, out] are transposed to [E, out, in], then each 32-value block along `in` gets the smallest power-of-two
scale that keeps its largest magnitude within E2M1's 6, values round to the nearest E2M1 magnitude with ties to the even
code, element 2j goes in the low nibble of byte j, and the scale is stored as exponent + 127. `quantize` below
implements that description independently. A swapped nibble order, a transposed matrix, another block axis or scale
bias would each change most bytes.
"""
import json
import os
import struct
import urllib.request

import pytest

pytest.importorskip("torch")
import torch
from safetensors import safe_open

import tiny_ergo

MODEL = tiny_ergo.MODEL
BF16_REPO = "Amazon-FMR/Ergo-bf16"
BF16_REVISION = "173c7520f36aca27fd694aeb5835c42b1a182827"  # 2026-12-02
LAYERS, EXPERTS, ROWS = (1, 31, 63), (0, 131, 255), 64  # ROWS: the first 64 `in` rows of each expert, two MX blocks
release = pytest.mark.skipif(not os.environ.get("ERGO_BF16_RELEASE"),
                             reason="opt-in (downloads ~14 MB): ERGO_BF16_RELEASE=1")
checkpoint = pytest.mark.skipif(not os.path.isfile(f"{MODEL}/model.safetensors.index.json"), reason=f"needs {MODEL}")
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[rows, K] floats -> MXFP4 codes [rows, K/2] u8 and E8M0 scales [rows, K/32] u8, as described above."""
    rows, K = x.shape
    blocks = x.float().reshape(rows, K // 32, 32)
    amax = blocks.abs().amax(-1).clamp(min=1e-30)
    # The smallest e with amax / 2^e <= 6, i.e. ceil(log2(amax / 6)), exactly: frexp gives amax/6 = m * 2^p, m in [.5, 1).
    m, p = torch.frexp(amax / 6.0)
    e = torch.where(m == 0.5, p - 1, p)
    mag = torch.ldexp(blocks.abs(), -e.unsqueeze(-1))  # in [0, 6]
    dist = (mag.unsqueeze(-1) - E2M1).abs()
    nearest = dist == dist.min(-1, keepdim=True).values
    even = nearest & (torch.arange(8) % 2 == 0)
    code = torch.where(even.any(-1), even.float().argmax(-1), nearest.float().argmax(-1)).to(torch.uint8)
    code = code | (((blocks < 0) & (code != 0)).to(torch.uint8) << 3)
    pairs = code.reshape(rows, K // 2, 2)
    return pairs[..., 0] | (pairs[..., 1] << 4), (e + 127).to(torch.uint8)


def test_quantize_known_values():
    """Ties to the even code, the block scale, the sign of zero, and the nibble order on a hand-made block."""
    x = torch.zeros(1, 32)
    x[0, :8] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -6.0])  # every midpoint, then the block max
    x[0, 8] = -0.1  # rounds to zero: no sign bit
    q, s = quantize(x)
    assert s.tolist() == [[127]]  # max 6 needs no scaling
    codes = [(b >> (4 * n)) & 0xF for b in q[0].tolist() for n in (0, 1)]
    assert codes[:9] == [0, 2, 2, 4, 4, 6, 6, 8 | 7, 0]  # 0.25->0, 0.75->1.0, 1.25->1.0, ..., 5->4, -6
    assert quantize(torch.full((1, 32), 3.0))[1].tolist() == [[126]]  # 3 = 6 * 2^-1


def _get(fname: str, start: int, length: int) -> bytes:
    url = f"https://huggingface.co/{BF16_REPO}/resolve/{BF16_REVISION}/{fname}"
    headers = {"Range": f"bytes={start}-{start + length - 1}"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
        assert r.status == 206, r.status
        return r.read()


@pytest.fixture(scope="module")
def bf16_index():
    data = _get("model.safetensors.index.json", 0, 1 << 20)  # the whole file (~90 KB)
    return json.loads(data)["weight_map"]


def bf16_rows(index, name: str, expert: int, rows: int) -> torch.Tensor:
    """The first `rows` rows of one expert of a BF16 release stack [E, in, out] -> fp32 [rows, out]."""
    fname = index[name]
    (n,) = struct.unpack("<Q", _get(fname, 0, 8))
    info = json.loads(_get(fname, 8, n))[name]
    E, in_dim, out_dim = info["shape"]
    assert info["dtype"] == "BF16" and rows <= in_dim
    start = 8 + n + info["data_offsets"][0] + expert * in_dim * out_dim * 2
    raw = bytearray(_get(fname, start, rows * out_dim * 2))
    return torch.frombuffer(raw, dtype=torch.bfloat16).view(rows, out_dim).float()


@release
@checkpoint
@pytest.mark.parametrize("layer", LAYERS)
@pytest.mark.parametrize("proj", ["up_proj", "down_proj"])
def test_checkpoint_bytes_are_the_bf16_release_quantized(bf16_index, layer, proj):
    name = f"layers.{layer}.feed_forward.{proj}"
    with open(f"{MODEL}/model.safetensors.index.json") as f:
        fname = json.load(f)["weight_map"][name]
    with safe_open(f"{MODEL}/{fname}", "pt") as fh:
        for e in EXPERTS:
            q = fh.get_slice(name)[e:e + 1, :, : ROWS // 2][0]  # [out, ROWS/2]
            s = fh.get_slice(name + "_scale")[e:e + 1, :, : ROWS // 32][0]  # [out, ROWS/32]
            x = bf16_rows(bf16_index, name, e, ROWS).t()  # [in, out] -> [out, in]
            q_ref, s_ref = quantize(x)
            assert torch.equal(s, s_ref), (name, e, (s != s_ref).float().mean().item())
            assert torch.equal(q, q_ref), (name, e, (q != q_ref).float().mean().item())


@release
@checkpoint
def test_other_tensors_are_the_bf16_release(bf16_index):
    """The quantizer copies everything but the expert stacks: a few small tensors, byte for byte."""
    names = ["layers.1.feed_forward.router_bias", "layers.1.attention.q_norm.weight",
             "layers.63.post_ffn_residual.scale", "norm.weight"]
    with open(f"{MODEL}/model.safetensors.index.json") as f:
        wmap = json.load(f)["weight_map"]
    for name in names:
        fname = bf16_index[name]
        (n,) = struct.unpack("<Q", _get(fname, 0, 8))
        info = json.loads(_get(fname, 8, n))[name]
        begin, end = info["data_offsets"]
        theirs = _get(fname, 8 + n + begin, end - begin)
        with safe_open(f"{MODEL}/{wmap[name]}", "pt") as fh:
            ours = fh.get_tensor(name).contiguous().view(torch.uint8).numpy().tobytes()
        assert ours == theirs, name
