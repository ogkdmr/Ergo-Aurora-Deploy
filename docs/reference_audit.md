# Reference audit: the plugin vs. Hugging Face transformers' Ergo

Issue #6. Every place where the plugin (`plugin/vllm_ergo_xpu`) and an independent implementation of Ergo differ, or
could differ, and what was checked. The reference is Hugging Face transformers' Ergo, `transformers==5.26.0`
(2026-12-04). It contains the model (b5345886a, transformers PR #51575) and the per-expert post-norm fix for the stock
experts backends (fe0951406, transformers PR #51615); `models/ergo/` has had no change since. Secondary references:
- upstream vLLM's `vllm/models/ergo/nvidia/` as merged (d6ee23fd, vLLM PR #71117), the plugin's port source;
- NeMo Automodel's `nemo_automodel/components/models/ergo/` (6797b5e9), whose provenance note cites SGLang's
  `ergo_naive_reference.py`;
- SGLang PR #54467's `quantize_ergo_checkpoint.py`, which made the MXFP4 release from the BF16 one.

Verdicts: **identical** (same math and same rounding points), **numeric** (same math, a harmless difference in
rounding or precision, size given), **BUG**.

## Bugs

None found. The port's architecture, weight layout and dataflow match the reference everywhere checked, and no path
in its math makes a NaN from finite inputs (see "NaN and inf" below). The numeric differences are all at BF16
rounding level or smaller. The largest are the plugin's deliberate BF16 logits (16) and the TP/EP all-reduces in BF16
(17), which the node-side comparison (`scripts/hf_reference_logits.py`) measures on the real checkpoint.

## Evidence

- **MXFP4 dequantization, real checkpoint** (`tests/reference/test_mxfp4_dequant.py`): layers 1, 31, 63, experts 0,
  131, 255, up_proj and down_proj (6.0e8 values): transformers' `convert_moe_packed_tensors`, tests/test_moe.py `deq`,
  vllm_xpu_kernels' `dequant_wei(..., "mxfp4")` on the exact views `ErgoXpuFusedMoe` hands its kernel, and the replay's
  copy agree **bit for bit**. The BF16 dequantization is exact. Only the 63 MoE layers' routed `up_proj`/`down_proj`
  (+ `_scale`) are quantized; the dense MLP, shared expert, attention, router and head are BF16, embeddings and every
  norm and scale FP32 (all 1275 headers).
- **Ground truth for the layout** (`tests/reference/test_mxfp4_vs_bf16_release.py`, opt-in, ~14 MB over HTTP):
  Amazon's BF16 weights (Amazon-FMR/Ergo-bf16 @ 173c7520), re-quantized by an independent implementation of the
  exporter's documented algorithm, reproduce the MXFP4 checkpoint's codes and scales **byte for byte** (first 64 input
  rows of the same 3 experts x 2 projections x 3 layers). That fixes [E, out, in/2] with 32-blocks along `in`, low
  nibble first, E8M0 bias 127, without trusting either implementation. Non-expert tensors are byte-identical between
  the two releases.
- **Forward on a tiny random Ergo** (`tests/reference/test_hf_forward.py`): the released config.json with small sizes
  (8 layers, 3 and 7 global, window 8, 16 experts top-4, dense layer 0, shared expert), every parameter random, the
  experts random MXFP4. HF writes the checkpoint (`save_pretrained`, its reverse conversion mapping) and loads it back;
  the replay of the plugin's forward (`tests/reference/ergo_mirror.py`, ops.py's functions, the plugin's loader rules)
  reads the MXFP4 version. In FP32: identical expert selection in every MoE layer, residual stream and logits within
  8e-7 relative (L2), for all three HF experts backends (eager, grouped_mm, batched_mm). A mutation run applied 26
  plausible porting bugs one at a time to the replay; the FP32 test fails for 25 of them: the window off by one either
  way, NeoX RoPE, RoPE on global layers, the bias in the routing weights, no renormalization, no 2*sqrt(2), softmax
  scores, the expert norm missing or with the wrong expert's scale, the FP4 nibbles swapped, the residual gate formula,
  its two coefficients swapped, K and V swapped, the GQA head mapping, the q/k norm weights swapped, the shared norm or
  a post-norm weight missing, the next layer's norm taken before the residual update, ReLU for ReLU^2, theta 1e4,
  1/D attention scaling, and `wo`, `gate_kernel` or the shared expert loaded without their transposes. The 26th, an
  E8M0 bias of 128 (every expert weight halved), cannot change the forward pass: an RMSNorm follows every expert, and
  a power-of-two factor commutes with BF16 rounding and cancels in the norm (up to its 1e-12 eps). The dequantization
  tests pin the bias instead.
- **Real weights, one layer** (`tests/reference/test_real_layer.py`): the checkpoint's layer 0 (dense MLP, local
  attention with RoPE, the real norm weights and residual gates) through transformers' modules and through the replay,
  FP32 on CPU: 2e-7 relative. An MoE layer needs ~35 GB in transformers' module; the node script covers those.
- **The node script's reference path** (`tests/reference/test_hf_reference_logits.py`): building transformers'
  layers one at a time from the MXFP4 checkpoint, with transformers' own rename/transpose rules and dequantization,
  gives the same parameters and dtypes as `from_pretrained(dtype=bfloat16)` and the same logprobs to the last bit.

## Audit list

| # | Item | Plugin | Hugging Face (5.26.0) | Verdict |
|---|---|---|---|---|
| 1 | Norm eps | `rms_norm_eps` = 1e-12 for every norm | same, every `ErgoRMSNorm`/`ErgoExpertNorm` | identical |
| 2 | RMSNorm formula | `x * rsqrt(mean(x^2) + eps) * w` in FP32 (`ops.rms_norm`) | `F.rms_norm(x.float(), w.float(), eps)` | identical |
| 3 | Norm placement | attention_norm -> attn -> post_attention_norm -> gate; ffn_norm -> FFN -> post_ffn_norm -> gate; final norm. Fused at sublayer boundaries (`residual_norm`), next layer's input norm included | input_layernorm, post_attention_layernorm, pre_feedforward_layernorm, post_feedforward_layernorm, model.norm, one module each | identical |
| 4 | QK norm | per head (head_dim), FP32 weights, before RoPE, not on V | same | identical |
| 5 | QK norm + RoPE rounding (BF16) | norm and RoPE in FP32, rounded to BF16 once (as upstream's fused kernel) | q/k rounded to BF16 after the norm, RoPE in FP32, rounded again | numeric: one extra BF16 rounding in HF |
| 6 | RoPE style | interleaved (GPT-J): pairs (2i, 2i+1) | `rotate_half` on `x[..., ::2]`/`x[..., 1::2]`, `repeat_interleave` cos/sin | identical |
| 7 | RoPE theta, layers | 1e6 (`rope_theta`); local layers only, global layers NoPE (`(i+1) % 4 == 0`) | `rope_parameters = {"sliding_attention": theta 1e6, "full_attention": None}`, same layer rule | identical |
| 8 | RoPE frequencies | inverse frequencies and angles in FP64, cos/sin rounded to FP32 | inverse frequencies in FP32, angles in FP64 (as NeMo; upstream vLLM: all FP32) | numeric: relative q-k phase within the 512 window differs by <= 511 * 2^-24 rad = 3e-5 rad, at any position |
| 9 | Attention scaling | `head_dim ** -0.5`; times `global_attention_scale` on global layers if set (unset in the release) | `head_dim ** -0.5` with head_dim = hidden / heads (= 128, the config's); q and k times sqrt(scale) on global layers | identical (FP32 test with scale 1.7: 9e-7); in BF16 HF rounds q*sqrt(s), k*sqrt(s) once more |
| 10 | Sliding window | vLLM `per_layer_sliding_window=512`, flash-attention `window_size=(511, 0)`: the query and the 511 tokens before it | `kv_idx > q_idx - 512`: the same 512 tokens (NeMo: `distance < 512`) | identical; both off-by-one directions fail the tiny test. The XPU kernel's window and vLLM's sliding-window KV freeing are only covered end to end, by the node script's 640-token prompt |
| 11 | GQA, QKV layout | fused `wqkv` [(64+8+8)*128, 8192], q, k, v blocks head-major; query head h on KV head h // 8; vLLM's QKV loader splits the fused tensor by the same sizes for TP | `qkv_proj` split (64, 8, 8) heads; `repeat_kv` | identical |
| 12 | Router logits | FP32 matmul of the BF16 input and BF16 gate (`gate_kernel` [H, E] transposed) | `gate.linear` FP32 (from the same BF16 values), `F.linear(x.float(), w.float())` | identical |
| 13 | Routing | sigmoid; top-8 of score + `router_bias`; weights = scores (no bias), / clamp_min(sum, 1e-20), * 2*sqrt(2) | `e_score_correction_bias` = `router_bias`; / (sum + 1e-20), * `moe_routed_scaling_factor` | identical (the epsilon forms agree for any sum of sigmoid scores) |
| 14 | Routing weight dtype | FP32 | `topk_weights.to(hidden dtype).float()`: rounded to BF16 in a BF16 run | numeric: 2^-9 relative per weight, HF only |
| 15 | Experts | up -> ReLU^2 -> down (no gate), GEMM outputs rounded to BF16; per-expert RMSNorm (own [H] scale from `expert_output_norm.scale`) before the top-k sum; each normalized route rounded to BF16, weighted sum in FP32, rounded once | same (`_apply_post_expert_norm` on every backend since transformers PR #51615; eager, grouped_mm, batched_mm agree) | identical |
| 16 | Final norm, logits dtype | final RMSNorm in FP32, hidden rounded to BF16, BF16 lm_head GEMM: **BF16 logits** (README: deliberate) | final norm FP32, BF16 operands, FP32 accumulation: **FP32 logits** (upstream vLLM: `head_dtype` float32; NeMo: FP32 logits) | numeric, documented: logits rounded to 8 significant bits, i.e. by up to 0.06 for magnitudes in [16, 32) and 0.25 in [64, 128) (the CPU replay saw logits of magnitude up to 68). vLLM 0.26 can run the head in FP32 with `--hf-overrides '{"head_dtype": "float32"}'` (on XPU it casts the 2 GiB/rank head to FP32 per step) |
| 17 | TP/EP reductions | `wo` and `shared_down_proj` row-parallel, and the EP partial routed sums (each rank's own BF16 sum), all-reduced in BF16 over 4 tiles | one device, FP32 accumulation inside each GEMM and over the 8 routes | numeric: a few extra BF16 roundings per layer (issue #6's "all-reduce in BF16"); measured only end to end |
| 18 | Expert activations | BF16 into the MXFP4 GEMMs | BF16 (dequantized BF16 experts) | identical. Both differ from Amazon's serving stack and upstream vLLM, which quantize expert inputs to MXFP8 for MXFP4/MXFP8 checkpoints (`qat_activation_key=kMxfp8Dynamic`; #5) |
| 19 | MXFP4 layout | [E, out, in/2] codes, [E, out, in/32] E8M0, low nibble = even element, 2^(s-127), as the XPU kernel reads | `convert_moe_packed_tensors` on [E, out, in/32, 16] blocks -> [E, in, out] (HF's experts layout) | identical, bit for bit, and byte-exact against the BF16 release (Evidence) |
| 20 | Expert norm weights | `expert_output_norm.scale` [E, H] FP32, sliced with the same EP range as the experts, indexed by local slot | `post_expert_norm.weight` [E, H], indexed by expert id | identical (distinct random scales per expert; "expert 0's scale" mutation caught) |
| 21 | Shared expert | up -> ReLU^2 -> down (TP-sharded, all-reduced), RMSNorm with `shared_expert_output_norm.scale`, rounded to BF16, added to the routed sum in BF16; not scaled by 2*sqrt(2); `shared_up_proj`/`shared_down_proj` stored [in, out] and transposed | same; HF writes and reads them as [in, out] too (NeMo, upstream: same) | identical. Square in the release (8192 x 8192), so only values can catch a missing transpose: the tiny test uses 96 x 128 |
| 22 | Shared-sum rounding dtype | `residual_norm` (torch, Triton and upstream's kernel) round the routed + shared sum to BF16 whatever the model dtype | rounds to the branch dtype | numeric, BF16 serving only: in an FP32 model the plugin's MoE layers would carry a BF16 rounding (2e-3 relative in the tiny test). A latent assumption, harmless at `--dtype bfloat16` |
| 23 | Gated residual | `sigmoid(s) * b + rc * r`, rc = sqrt(1 - sigmoid(s)^2) for s < 1, else sigmoid(s) * sqrt(2e^-s + e^-2s) | `sigmoid(w) * b + sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2) * r` | identical math, both free of cancellation; numeric at ULP level (tested at s = 12, 20, -12, 0.999 and N(0, 4)) |
| 24 | Residual stream | FP32 from the FP32 embedding through every layer, also across PP stages | FP32 (`_keep_in_fp32_modules_strict`) | identical |
| 25 | Embeddings | FP32 table, plain lookup (no sqrt(H) scale) | FP32 `nn.Embedding` (padding_idx only affects gradients) | identical |
| 26 | Tied embeddings | `tie_word_embeddings: false`; `tok_embeddings.weight` (FP32) and `output.weight` (BF16) loaded separately | no `_tied_weights_keys`: never tied | identical |
| 27 | Dense layer 0 | `feed_forward.up/down.weight` [out, in], ReLU^2 | `mlp.up_proj/down_proj`, no transpose, `ACT2FN["relu2"]` | identical |
| 28 | Per-expert norm flag | applies the norm, does not read `moe_expert_output_rms_norm` (true in the release) | always applies it | identical for the release; upstream refuses `false`, the plugin would silently normalize (robustness only) |

## NaN and inf (job 9159870)

**What happened.** Greedy chat completions with `logprobs` and `top_logprobs: 5` (BF16 KV, eager, Triton kernels):
requests 4 and 5 of 24, `code_rust` and `code_shell`, back to back, came back as HTTP 400 "Out of range float values are
not JSON compliant: nan". Each was answered after its usual ~10 s, so at least one decode step's logits held a NaN. The
rerun of all 24 had no error. Only 9 of the 22 comparable outputs matched exactly, so the run is nondeterministic, and
128 new tokens keep every context below the 512-token window.

**Verdict: the plugin's math cannot make a NaN from finite inputs, and neither can transformers'.** Where a non-finite
value appears, the next RMSNorm turns it into NaN (inf * rsqrt(inf) = inf * 0), and the KV cache carries it on.
`tests/reference/test_nan_paths.py` (CPU, 25 tests) pins down each point below with crafted inputs to ops.py, to
`ErgoMoE.route` itself and to transformers' modules. A CPU replay of both prompts through the plugin's math in BF16, on
the real weights, is described below the table.

| # | Candidate | Plugin | transformers | Verdict |
|---|---|---|---|---|
| 1 | E8M0 scale 0xFF (NaN in the OCP MX spec) | not guarded: raw bytes go to the XPU kernel (moe.py:36-40), whose reference reads 0xFF as NaN; test_moe's `deq` gives inf/NaN | `convert_moe_packed_tensors`: inf/NaN, not guarded | **not the cause**: all 126 scale tensors (3.4e10 bytes) lie in 94..126 (2^-33..2^-1), no 0xFF or 0x00; every BF16/FP32 tensor is finite. Bytes 253 and 254 would overflow too (6 * 2^126 > 3.4e38) |
| 2 | Router 0/0 | FP32 logits and sigmoid (moe.py:206-209); sum `clamp_min(1e-20)` (moe.py:212), Triton `tl.maximum(sum, 1e-20)` (triton_ops.py:182) | FP32 (`ErgoLinearWithFP32Output`, FP32 sigmoid), `/ (sum + 1e-20)` | **impossible**: all-zero scores give zero weights (tested at logits of -1e4) |
| 3 | RMSNorm eps 1e-12 | FP32 everywhere: ops.py:21-22, triton_ops.py:31-47 (sublayer boundary), 92-96 (q/k), 139-142 (per-expert); 1e-12 is a normal FP32 number | FP32 (`F.rms_norm(x.float())`) | **cannot create NaN**: an all-zero row (q/k head, expert output) stays 0; a finite row above 1.8e19 silently becomes 0 (x^2 overflows); only inf/NaN in gives NaN out. No FP16 anywhere |
| 4 | Gated residual sqrt(1 - sigmoid^2) | stable form (ops.py:59-67): s < 1 takes sqrt(1 - s^2) with s <= 0.731, else s * sqrt(2e^-s + e^-2s); the Triton kernel reads these precomputed coefficients | sqrt(1 + sigmoid) * exp(-softplus / 2) | **impossible** for any finite scale. The release's go to +-18.6, where sigmoid rounds to 1 and the naive form would drop the residual (0, not NaN) |
| 5 | Attention row all -inf | causal, window counts the current token (model.py:61-65) | same | **impossible**: every query keeps its own key |
| 5 | Softcapping | none | none | n/a |
| 5 | Logits dtype | BF16 lm_head GEMM (model.py:211-213, 228-229) | FP32 | **cannot create NaN**: overflow needs a logit above 3.4e38; NaN logits mean a NaN hidden state |
| 5 | Uninitialized buffers | `torch.empty` for the remap, GEMM1, activation and (Triton path) GEMM2 outputs (moe.py:56, 58, 73, 79, 84); the Triton gather reads only local routes' rows | n/a | only if an XPU kernel leaves a row it owns unwritten; test_moe.py on XPU sees no such hole |
| 5 | RoPE table index | Triton q/k kernel loads `cos[p]` unchecked (triton_ops.py:98-100); the torch path would raise | n/a | latent only: positions stay below `max_model_len`, the table's size |

**CPU replay.** `code_rust` and `code_shell` as the rerun generated them (prompt ids rebuilt by transformers' chat
template, sha256 equal to the probe's), through the plugin's math in BF16, one real layer at a time
(`tests/reference/replay_generation.py`, 34 min, 30 GB):
- **No non-finite value** at any layer, op or position: 2 x 128 generated positions, teacher-forced on the rerun's
  tokens.
- **Largest |activation|:** an expert GEMM output of 1.2e5 (layer 5), residual stream 5.0e3, next-layer inputs 760,
  logits 68. That is 33 orders of magnitude below BF16's overflow and 14 below RMSNorm's FP32 x^2 overflow.
- **Against the server's logprobs** for the same tokens: top-1 agreement 95.3% (`code_rust`) and 98.4%
  (`code_shell`), mean |Δlogprob| 0.062 and 0.036 nats (max 2.47 and 0.72, single positions).

That gap is above the server's own run-to-run noise in the same job (mean 0.0135, max 0.47), as expected where kernels,
BF16 all-reduces and accumulation orders differ. The node script's transformers reference will show how much of it is
numeric.

**What to run on the node** (no plugin change):
- `VLLM_COMPUTE_NANS_IN_LOGITS=1` on the server. vLLM counts the NaNs in each request's logits and logs them. 262144
  per step means a NaN hidden state; fewer means the head.
- The quality set several times with `ERGO_TRITON=0` as an A/B against the default. The torch path zero-fills the
  GEMM2 output, the Triton path does not.
- The two prompts with `stream: true`. The stream breaks at the first NaN token, which shows the position and
  whether the text after it degrades (a NaN in the KV cache poisons every later position).

**Possible plugin changes** (not made here):
- Allocate GEMM2's (and GEMM1's) output with `torch.zeros` in both paths (moe.py:73, 84). A kernel that misses a row
  would then give 0, not garbage. Cost: a memset of 8 x 8192 BF16 per MoE layer and decode step, 268 MB per
  2048-token prefill chunk.
- An env-gated sentinel (`ERGO_NAN_CHECK=1`) in `ErgoDecoderLayer.forward` (model.py:137-154), after attention, the
  FFN and each `residual_norm`, and in `ErgoXpuFusedMoe.__call__` after each GEMM. It would OR `~isfinite(t).any()`
  into one device flag per step, recording the first (layer, op), with one sync per step. It names the layer, op
  and rank that first went non-finite.

## Other observations

- transformers cannot load this MXFP4 checkpoint: its MXFP4 quantizer only handles GPT-OSS (`*_blocks`/`*_scales`),
  and the model card points transformers users to the BF16 release. The node script dequantizes with transformers'
  routine instead, so the reference holds exactly the weights vLLM serves; a BF16-release reference would add the
  MXFP4 quantization error to every comparison.
- transformers 5.26 enables Hub kernels in `from_pretrained` by default (and then needs the `kernels` package); the
  reference passes `use_kernels=False` to run its own PyTorch modules.
- HF's batched_mm experts backend gathers one [H, I] weight per route, ~34 GB at 64 tokens on the real model; the node
  script uses eager experts, which test_hf_forward.py shows equal to grouped_mm and batched_mm.
- Not correctness: every local layer's `InterleavedRope` builds its own cos/sin tables for `max_model_len` (2 x
  max_len x 64 FP32 = 64 MiB per layer at 128K), ~1 GiB per tile at PP=3 that could be one shared table.

## Not covered on a login node

TP/EP/PP sharding and the BF16 all-reduces, the XPU kernels (cutlass MXFP4 grouped GEMM, flash attention, the Triton
kernels; tests/test_moe.py and tests/test_triton_ops.py tie them to the torch references the replay uses), the sliding
window on the XPU kernel and in vLLM's KV cache, and the decode path (prompt logprobs exercise prefill). The node
script compares the real checkpoint end to end: `scripts/hf_reference_logits.py`.
