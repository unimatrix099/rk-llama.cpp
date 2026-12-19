# Training LFM3 for the NPU's 4-bit format: Unsloth QAT and the alternatives

**Question.** After GPTQ, LFM3-1.7B on the NPU's 4-bit path (W4A4) still has KLD 0.440 against 0.160 for 8-bit compute on the same file ([`w4a4-accuracy.md`](w4a4-accuracy.md)). The rest of the loss is the int4 activations. Can quantization-aware training (QAT), for example [Unsloth's](https://unsloth.ai/docs/blog/quantization-aware-training-qat), close it? Are there other ways?

**Answer.**
- **Training is the only option with real headroom.** On this hardware the activation error per matmul is already at the mathematical limit (measured 9.6%, limit 9.7%). Methods that only reshape activations have almost nothing left to gain. Training changes what the model does with the error, which no post-training method can.
- **Unsloth provides the training machinery, but not the NPU's quantizer.** It supports LFM3, QAT with LoRA or full fine-tuning, and quantization-aware distillation (QAD) from the 16-bit model. None of its QAT schemes quantizes activations to int4. Its "up to 70% of the loss recovered" is for schemes with 8-bit or float activations. We would plug in our own fake quantizer that copies the NPU path exactly. That is about 100 lines of PyTorch.
- **The other options are dominated on this NPU** by what is already measured. Each either costs the same speed as the mixed-precision option (ffn_down on 8-bit compute, KLD 0.322 at 418 t/s), or reshapes activations that are already at the limit. See the table below.
- **Expect a real but uncertain gain.** Published results at 1B scale show 4-bit activations are the hard part. Even the best post-training rotation methods lose about 7.5 accuracy points at W4A4 on Llama-3.2-1B, against about 1 point at W4A8. Evidence for QAT at W4A4 on small models is thin.

Date: 2026-12-03. Research only: nothing below was run.

## Why the remaining loss needs training

From [`w4a4-accuracy.md`](w4a4-accuracy.md):

- **Weights** are fixed numbers, so they can be re-rounded offline. GPTQ did that: KLD fell from 0.704 to 0.440.
- **Activations** are computed per token at run time. They are rotated (random signs + block Hadamard), then rounded to 16 levels with one scale per token over the whole row.
  - After the rotation they are close to Gaussian. A uniform 16-level quantizer of a Gaussian has at least about 9.7% relative error, and the backend measures 9.6%.
  - Finer scales would mean more NPU matmuls. Measured: one scale per 512 values cut prefill from 743 to 257 t/s, for KLD 0.704 to 0.623.
- **The file is not the problem.** The same QAD-Q4_0 file on 8-bit compute matches the CPU (0.160 vs 0.159).

So the error each matmul makes cannot shrink further. What can change is how much the model cares about it: smaller activation outliers, information spread so it survives 16 levels, later layers that correct earlier errors. That is what training with the exact quantizer in the loop teaches.

The existing QAD-Q4_0 file was trained for the CPU's format instead: one weight scale per 32 values, 8-bit activations, and no rotation. That is why its training does not carry over (`w4a4-accuracy.md`, section 2: "the QAD grid is no help once rotated").

## What Unsloth's QAT is

Read from the Unsloth sources on GitHub (`unslothai/unsloth`, main branch, 2026-12-03) and the TorchAO QAT module (`pytorch/ao`). The blog page itself could not be fetched from this environment; its claims below come from search results.

- **Method.** TorchAO inserts fake quantizers into the linear layers. In the forward pass, weights and/or activations are quantized and dequantized. In the backward pass, gradients pass through the rounding unchanged (straight-through estimator). After training, the fake quantizers become real ones.
- **Schemes** (`unsloth/precision/recipes.py`, the `qat:` recipes), each for full fine-tuning and LoRA:

  | Scheme | Activations | Weights |
  |---|---|---|
  | `int4` | 16-bit | int4, group 128 |
  | `int8` | 16-bit | int8 |
  | `int8-int4` (= `phone-deployment`) | int8 | int4 |
  | `fp8-int4` | fp8 | int4, group 128 |
  | `fp8-fp8` | fp8 | fp8, per row |
  | `nvfp4`, `mxfp8` | fp4 / fp8 | fp4 / fp8, microscaled |
  | `cactus` | int8 | int4, per group |

  **None quantizes activations to int4.**
- **QAD** (`unsloth/models/_qat_distill.py`): `qat_distill = coef` trains on `(1 - coef) * CE + coef * KL(teacher || student)`. The teacher is the same model with its fake quantizers and LoRA adapters off, so there is no second copy of the weights. This is the objective we want.
- **LFM3 is supported.** The training code carries LFM3-specific handling (`unsloth/models/vision.py`, LFM3 custom-code generate; `studio/.../lfm3_conv_fallback.py`). The "NPU" in Unsloth Studio (`npu_compat.py`) is AMD's FastFlowLM, not Rockchip.
- **Reported gains** (search results, not reproduced here): QAT recovers up to about 70% of the accuracy lost to plain quantization, and +1 to 3% on GPQA and MMLU-Pro. TorchAO's own figure is up to 66.9% for int4 QAT. All of these are for the schemes above, not W4A4.
- **License.** The QAT and distillation files carry `AGPL-3.0-only` headers. Using them to train is fine; copying their code into this repository is not.

**TorchAO's generic quantizer comes close but not exactly.** `IntxFakeQuantizeConfig(torch.int4, "per_token", is_symmetric=True)` for activations and `IntxFakeQuantizeConfig(torch.int4, "per_channel", is_symmetric=True)` for weights match the NPU's granularity. They differ in three ways:
- there is no Hadamard rotation;
- the clip factors (0.9 / 0.93) are missing;
- the range is -8..7 rather than the backend's ±7.

Training against a quantizer that differs from the hardware teaches the model the wrong noise. Hence a custom one.

## The fake quantizer the training needs

This is a copy of `ggml-rknpu2.cpp` (see "How the 4-bit path works" in `w4a4-accuracy.md`), for every matmul the backend runs on W4A4:

1. **Rotation, both operands.** `T = blockFWHT(hb) * diag(s)`:
   - `s` is the backend's sign vector, from `rknpu_w4_sign_seed(name, K_op, shared)` and mt19937;
   - `hb` is the largest power of two dividing K (2048 for K = 2048; 512 for `ffn_down`, K = 7680).
2. **Weights.** `scale = 0.93 * amax(row) / 7` per output row (per K-segment of 8192, so one per row for LFM3). Round half away from zero, clamp to ±7.
3. **Activations.** `scale = 0.9 * amax(token row) / 7` per token. Same rounding and clamp.
4. **Product.** `y = (q_a * s_a) . (q_w * s_w)` in the rotated space, which equals the original product up to quantization. The NPU accumulates in int16, which saturates, but the probe found no overflow on real activations (`results/w4a4/int16-probe.txt`), so the simulation can ignore it.
5. **Gradients.** Straight-through for both roundings. The scales take a gradient through amax, or are detached (detached is the usual choice).

Only the weights the backend puts on W4A4 get it: every LFM3 linear except the LM head, which `RKNPU_LMHEAD_W4` handles separately. Under the mixed configuration, `ffn_down` stays on 8-bit.

**Export, using what already exists:**
1. Trained weights to GGUF: `convert_hf_to_gguf.py`, kept at F16/BF16 or Q8_0.
2. `gptq-w4 <that gguf> <dir> --rtn --target <runtime gguf>` writes `.w4` codes.
   - The rounding rule is the one the model was trained against, so the codes are the trained grid.
   - The weights hash binds the codes to the runtime file.
3. Run with `RKNPU_W4_CODES=<dir>`.

No backend change is needed.

## Other options considered

| Option | What it does | Fit on the RK3588 NPU | Verdict |
|---|---|---|---|
| **QAT / QAD with the NPU's exact quantizer** | Trains the model to tolerate the format | Exact; codes load through `RKNPU_W4_CODES` | **Recommended**, starting with a small feasibility run |
| Learned rotations (SpinQuant) | Optimizes the rotation instead of using a random one; folded into the weights | Free at run time: the residual-stream rotation folds into the GGUF weights, and the backend's own Hadamard stays on top. Needs GGUF surgery (RMSNorm gains folded into the next linears). | Low expected gain: our activations already sit at the Gaussian limit that rotation aims for |
| FlatQuant | Learnable per-layer affine transforms | Online transforms of every activation on the CPU (a K x K matmul per token), the work the NPU is meant to take | Rejected: run-time cost |
| ResQ / QUIK | Keeps the top-variance 1/8 of activation channels (a PCA basis) in 8-bit, the rest 4-bit | One extra W8A8 matmul per layer, plus projections for inputs that are not on the residual stream. Our K-segment measurement (two segments: 407 t/s) suggests about 400 t/s. | Same speed as ffn_down on 8-bit (418 t/s, KLD 0.322); would have to beat that. Could be simulated with `w4a4-sim` before any board work |
| Bit-sliced 8-bit activations | `x = 8 * x_hi + x_lo` as two W4A4 matmuls, which is exact for int8 activations | Twice the matmuls: the speed of W8A8, which already has 8-bit weights | Dominated by plain W8A8 |
| Learned clip / scale only (OmniQuant LWC, LSQ, TorchAO `range_learning`) | Trains only the clip factors | The backend's clips are fixed (0.9 / 0.93); per-layer clips would need a small backend change | Small: clip retuning measured at up to 13% per matmul, noisy end to end |
| Finer activation scales | One scale per 512 values | Measured | Rejected (see `w4a4-accuracy.md`) |
| Mixed precision | Sensitive classes on W8A8 | Measured | Available now: KLD 0.322 at 418 / 21.3 t/s |

## What to expect from training

- **Small models suffer most from 4-bit activations.** [ReSpinQuant](https://arxiv.org/pdf/2604.11080) gives Llama-3.2-1B at W4A4 (4-bit KV) as SpinQuant 48.35 and FlatQuant 48.20 zero-shot average, against 55.75 at full precision: about -7.5 points. [SpinQuant](https://arxiv.org/html/2405.16406v4) at W4A8 on a 1B model loses only about 1 point (56.9 to 55.8). These rows come from different papers, so the comparison is indirect.
- **QAT at W4A4 has little published evidence.**
  - [LLM-QAT](https://www.researchgate.net/publication/384207258_LLM-QAT_Data-Free_Quantization_Aware_Training_for_Large_Language_Models) goes down to W4A8 only.
  - [EfficientQAT](https://aclanthology.org/2025.acl-long.498.pdf) and ParetoQ are weight-only. EfficientQAT degrades sharply at W4A4 according to [ZeroQAT](https://arxiv.org/html/2509.00031).
  - ZeroQAT reports W4A4 above FlatQuant (63.1 vs 58.8 in one table).
- **Our anchors:**

  | Configuration | KLD | Note |
  |---|---|---|
  | 4-bit + GPTQ | 0.440 | the floor without training |
  | ffn_down on 8-bit | 0.322 | the mixed option a trained model must beat at 4-bit speed |
  | 8-bit compute | 0.160 | the ceiling: the 4-bit file itself |

## Proposed plan

0. **Bit-exact quantizer (no GPU, about a day).**
   - Write the fake quantizer in PyTorch.
   - Test: for every LFM3 W4A4 tensor, its weight codes must equal `gptq-w4 --rtn` output byte for byte. On activation dumps, its output must match `w4a4-sim`.
   - Needs PyTorch on a machine with the model. Neither this container nor the board has it.
1. **Feasibility, LoRA + QAD (one GPU of 24 GB or more, a few hours).**
   - Unsloth with `qat_distill = 1.0`, our fake quantizer instead of a `qat_scheme`, and about 50M tokens of general text.
   - Measure KLD on the board with the same protocol (c512 x 8).
   - **Go** if KLD is clearly under 0.322, the mixed option. **Stop** if it is not under about 0.40.
2. **Full QAD (48-80 GB GPU, days).**
   - All weights trained, 0.5-2B tokens.
   - Then KLD, paired HellaSwag/WinoGrande, and the guard.

**Open questions for you:**
- Is there a GPU for steps 1-2: local, cloud, or rented?
- Does the LFM3 license allow fine-tuning and redistributing the fine-tuned weights for your use?
- Which text should be used for training? General web text, or your application's own domain if it has one.

## Sources

- Unsloth, Quantization-Aware Training (QAT): https://unsloth.ai/docs/blog/quantization-aware-training-qat
- Unsloth source: `unsloth/precision/recipes.py`, `unsloth/models/_qat_distill.py`, `unsloth/models/vision.py`, `studio/backend/core/inference/npu_compat.py` (github.com/unslothai/unsloth, main)
- TorchAO QAT: `torchao/quantization/qat/fake_quantize_config.py` (github.com/pytorch/ao, main); blog https://pytorch.org/blog/quantization-aware-training-in-torchao-ii/
- SpinQuant: https://arxiv.org/html/2405.16406v4
- ReSpinQuant: https://arxiv.org/pdf/2604.11080
- FlatQuant: https://github.com/ruikangliu/FlatQuant
- ResQ: https://arxiv.org/pdf/2412.14363, code https://github.com/utkarsh-dmx/project-resq
- LLM-QAT: https://www.researchgate.net/publication/384207258_LLM-QAT_Data-Free_Quantization_Aware_Training_for_Large_Language_Models
- EfficientQAT: https://aclanthology.org/2025.acl-long.498.pdf
- ZeroQAT: https://arxiv.org/html/2509.00031
- NVIDIA, Quantization-Aware Distillation for NVFP4: https://arxiv.org/pdf/2601.20088
