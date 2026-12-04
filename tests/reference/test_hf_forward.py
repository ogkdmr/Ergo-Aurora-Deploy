"""Hugging Face transformers' Ergo (the reference) against a replay of the plugin's forward (ergo_mirror), on a tiny
random Ergo with 24 input tokens. CPU, a few seconds.

Both sides start from the published checkpoint layouts: tiny_ergo writes the weights with HF's save_pretrained (HF's
reading of the layout) and HF loads them back with from_pretrained; the replay loads the MXFP4 version with the plugin's
loader rules. The tiny config is the released config.json with smaller sizes: a dense ReLU^2 layer 0, sigmoid top-k MoE
with selection bias, routed scaling 2*sqrt(2), shared expert and per-expert norms, layers 3 and 7 global NoPE, the
others interleaved RoPE with an 8-token window.

Skipped unless transformers has Ergo (5.26.0 or later; CI pins 5.14.1). On Aurora, a venv over the frameworks module:
    module load frameworks
    python -m venv --system-site-packages ~/.venvs/ergo-ref
    ~/.venvs/ergo-ref/bin/pip install --no-deps transformers==5.26.0 huggingface-hub==2.4.0 tokenizers==0.23.3
    ERGO_TRITON=0 PYTHONPATH=plugin ~/.venvs/ergo-ref/bin/python -m pytest -s tests/reference
"""
import pytest

pytest.importorskip("transformers.models.ergo.modeling_ergo", reason="needs transformers >= 5.26.0 (Ergo)")
import torch

import ergo_mirror
import tiny_ergo

SEQ = 24


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return tiny_ergo.build(tmp_path_factory.mktemp("tiny_ergo"))


@pytest.fixture(scope="module")
def input_ids(tiny):
    return torch.randint(0, tiny["config"]["vocab_size"], (SEQ,), generator=torch.Generator().manual_seed(1))


def hf_forward(model_dir, input_ids, dtype, experts_implementation=None):
    """HF's ErgoForCausalLM from the BF16-layout checkpoint. Returns FP32 logits [T, V], the embeddings and the residual
    stream after each layer, the top-k ids per MoE layer, and the smallest selection margin between the k-th and
    (k+1)-th expert."""
    from transformers import ErgoForCausalLM

    kwargs = {} if experts_implementation is None else {"experts_implementation": experts_implementation}
    # use_kernels=False: HF's own PyTorch modules, not Hub kernels (which 5.26 enables by default).
    model = ErgoForCausalLM.from_pretrained(model_dir, dtype=dtype, use_kernels=False, **kwargs).eval()
    out = {"residuals": [], "routes": {}, "margins": []}

    def router_hook(i):
        def hook(module, args, result):
            router_logits, _, topk_ids = result
            out["routes"][i] = topk_ids
            sel = (router_logits.float().sigmoid() + module.e_score_correction_bias).sort(-1, descending=True).values
            out["margins"].append((sel[:, module.top_k - 1] - sel[:, module.top_k]).min().item())
        return hook

    hooks = [model.model.embed_tokens.register_forward_hook(lambda m, a, r: out.__setitem__("embeds", r[0].float()))]
    hooks += [layer.register_forward_hook(lambda m, a, r: out["residuals"].append(r[0].float()))
              for layer in model.model.layers]
    hooks += [layer.mlp.gate.register_forward_hook(router_hook(i))
              for i, layer in enumerate(model.model.layers) if hasattr(layer.mlp, "gate")]
    with torch.no_grad():
        out["logits"] = model(input_ids[None]).logits[0].float()
    for h in hooks:
        h.remove()
    out["margin"] = min(out.pop("margins"))
    return out


def errors(a, b):
    """(max |a - b|, ||a - b|| / ||b||) against the reference b."""
    a, b = a.float(), b.float()
    return (a - b).abs().max().item(), ((a - b).norm() / b.norm()).item()


def table(title, config, ours, hf, keep=None):
    """Per-layer error rows (printed with -s) and their numbers. `keep` maps a layer to the token rows to compare."""
    rows = []
    for i, (a, b) in enumerate(zip(ours["residuals"], hf["residuals"])):
        kind = ("dense" if i < config["num_dense_blocks"] else "MoE") + \
            (" global" if (i + 1) % config["global_attention_every_n_layers"] == 0 else " local")
        rows_i = slice(None) if keep is None or i not in keep else keep[i]
        rows.append((f"layer {i} ({kind})", *errors(a[rows_i], b[rows_i])))
    rows.append(("logits", *errors(ours["logits"], hf["logits"])))
    print(f"\n{title}\n{'':<22}{'max abs':>12}{'rel (L2)':>12}")
    for name, mx, rel in rows:
        print(f"{name:<22}{mx:>12.3e}{rel:>12.3e}")
    return rows


def ours(model_dir, input_ids, dtype, pin_shared_rounding=True):
    mirror = ergo_mirror.ErgoMirror(str(model_dir), dtype)
    logits, residuals = mirror.forward(input_ids, pin_shared_rounding=pin_shared_rounding)
    return {"logits": logits, "residuals": residuals, "routes": mirror.routes}


def route_flips(ours_routes, hf_routes):
    """Per MoE layer, a bool [T]: the token's set of top-k experts differs between the two sides."""
    assert sorted(ours_routes) == sorted(hf_routes)
    return {i: (ours_routes[i].long().sort(-1).values != hf_routes[i].long().sort(-1).values).any(-1)
            for i in hf_routes}


def same_routes(ours_routes, hf_routes):
    return {i: f.sum().item() for i, f in route_flips(ours_routes, hf_routes).items()}


def test_hf_reload_matches_saved_weights(tiny):
    """HF's from_pretrained gives back what save_pretrained wrote: its conversion mapping round-trips."""
    from transformers import ErgoForCausalLM

    loaded = ErgoForCausalLM.from_pretrained(tiny["bf16"], dtype=torch.float32, use_kernels=False).state_dict()
    saved = tiny["model"].state_dict()
    assert sorted(loaded) == sorted(saved)
    for k in saved:
        assert torch.equal(loaded[k], saved[k]), k


@pytest.mark.parametrize("experts_implementation", ["eager", "grouped_mm", "batched_mm"])
def test_fp32_forward_matches_hf(tiny, input_ids, experts_implementation):
    """FP32 on both sides: same routes in every MoE layer, residual stream and logits equal to FP32 rounding. The
    plugin's BF16 rounding of the shared-expert sum is pinned to FP32 here (test below)."""
    hf = hf_forward(tiny["bf16"], input_ids, torch.float32, experts_implementation)
    assert hf["margin"] > 1e-5, f"near-tie in expert selection ({hf['margin']:.2e}); pick another seed"
    mine = ours(tiny["mxfp4"], input_ids, torch.float32)
    assert same_routes(mine["routes"], hf["routes"]) == {i: 0 for i in hf["routes"]}
    rows = table(f"FP32, HF experts_implementation={experts_implementation} (min selection margin {hf['margin']:.1e})",
                 tiny["config"], mine, hf)
    for name, mx, rel in rows:
        assert rel < 1e-5, f"{name}: rel err {rel:.2e}"


def test_fp32_with_the_plugins_bf16_shared_sum(tiny, input_ids):
    """Unpinned, the replay rounds routed + shared expert output to BF16 as ops.residual_norm_torch (and the Triton
    kernel, and upstream's) always does: a BF16-sized error in the MoE layers, none in the dense layer."""
    hf = hf_forward(tiny["bf16"], input_ids, torch.float32)
    mine = ours(tiny["mxfp4"], input_ids, torch.float32, pin_shared_rounding=False)
    rows = table("FP32, shared-expert sum rounded to BF16 (as the plugin)", tiny["config"], mine, hf)
    assert rows[0][2] < 1e-5  # layer 0 is dense: no shared expert
    assert all(1e-5 < rel < 2e-2 for _, _, rel in rows[1:])


def test_bf16_layers_close_to_hf(tiny, input_ids):
    """BF16 branches on both sides (both keep embeddings, norms, residual gates and the router in FP32), each layer fed
    HF's own input so that differences do not compound. The rounding points differ (q/k rounded once vs twice, HF's
    router weights rounded to BF16, BF16 vs FP32 logits), which can flip a near-tie in expert selection: such tokens
    are counted and left out of the layer's error, the rest must agree to BF16 rounding."""
    hf = hf_forward(tiny["bf16"], input_ids, torch.bfloat16)
    mirror = ergo_mirror.ErgoMirror(str(tiny["mxfp4"]), torch.bfloat16)
    inputs = [hf["embeds"]] + hf["residuals"][:-1]
    mine = {"residuals": [mirror.layer_from(i, x) for i, x in enumerate(inputs)],
            "logits": mirror.logits_from(hf["residuals"][-1])}
    flips = route_flips(mirror.routes, hf["routes"])
    counts = {i: f.sum().item() for i, f in flips.items()}
    rows = table(f"BF16, each layer on HF's input, tokens with a flipped expert set left out ({counts})",
                 tiny["config"], mine, hf, keep={i: ~f for i, f in flips.items()})
    for name, mx, rel in rows:
        assert rel < 2e-2, f"{name}: rel err {rel:.2e}"
    assert sum(counts.values()) <= 0.05 * SEQ * len(counts), counts


def test_global_attention_scale(tiny, tmp_path, input_ids):
    """A config with global_attention_scale (unset in the release): HF scales q and k by its square root, the plugin
    the softmax scale by it. Same weights as `tiny`, whose output the scale must change."""
    scaled = tiny_ergo.build(tmp_path, global_attention_scale=1.7)
    hf = hf_forward(scaled["bf16"], input_ids, torch.float32)
    assert (hf["logits"] - hf_forward(tiny["bf16"], input_ids, torch.float32)["logits"]).abs().max() > 1e-2
    assert hf["margin"] > 1e-5, f"near-tie in expert selection ({hf['margin']:.2e}); pick another seed"
    mine = ours(scaled["mxfp4"], input_ids, torch.float32)
    assert same_routes(mine["routes"], hf["routes"]) == {i: 0 for i in hf["routes"]}
    for name, mx, rel in table("FP32, global_attention_scale=1.7", scaled["config"], mine, hf):
        assert rel < 1e-5, f"{name}: rel err {rel:.2e}"
