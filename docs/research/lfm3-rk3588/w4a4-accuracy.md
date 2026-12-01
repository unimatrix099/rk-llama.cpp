# Why LFM3 loses accuracy on the NPU's 4-bit path, and what could fix it

**Question.** On the RK3588 NPU, LFM3-1.7B runs at 778 t/s prefill on the 4-bit path (W4A4) against 347 t/s on the 8-bit path (W8A8). But W4A4 costs 11.5 HellaSwag points (41.25 vs 52.8 for the CPU's Q4_0). Is that a mathematical limit of 4-bit, or an implementation problem?

**Answer.** Both, about half each:

- **Activations: a mathematical limit.** The NPU's int4 mode needs the activations in 4 bits too. After the Hadamard rotation they are close to Gaussian, and a uniform 16-level quantizer of a Gaussian has about 10% relative error at best. The backend is already there (measured 9.6%). Finer scale groups can beat the bound slightly, but each group is an extra NPU output to dequantize on the CPU.
- **Weights: an implementation problem.** The QAD-Q4_0 file was trained for the CPU's format: one scale per 32 weights, and 8-bit activations. The backend rotates those weights and rounds them again to one scale per row, which discards that training and adds about as much error as the activations do. GPTQ rounding removes this excess on calibration data; out-of-sample confirmation needs a larger calibration set (see *GPTQ*).
- **Ruled out:**
  - accumulator overflow: never happens on real activations, and the hardware saturates rather than wrapping;
  - a single bad layer: the damage is spread across every weight class;
  - clip retuning: helps by up to 13% and is noisy.

**Expected ceiling.** Fixing the weights takes the per-matmul error from 15.3% to about 11.5%, the activation-only level, against 6.3% for the CPU's Q4_0. Parity with the CPU is out of reach on the 4-bit path, but a large part of the gap should close. That needs the end-to-end experiment under *Next step* to confirm.

All measurements: Orange Pi 5 Ultra, branch `feat/lfm3-npu` at `f5f6b2b`, LFM3-1.7B. The tools are in `docs/backend/rknpu2-w4a4-sim/`.

## How the 4-bit path works

From `ggml-rknpu2.cpp`, `rknpu2-calibration.cpp` and `rknpu2-quantization.cpp`:

1. **Rotation.** Each weight gets random ±1 signs, seeded by its name, and a Hadamard transform in blocks of the largest power of two dividing K. LFM3's blocks:
   - 2048 for everything with K = 2048;
   - 512 for `ffn_down` (K = 7680).

   The activations get the same rotation, so the product is unchanged.
2. **Weights:** int4, one scale per output row over all of K: scale = 0.93 · amax / 7, round half away from zero, clamp to ±7.
3. **Activations:** int4, one scale per token over all of K: scale = 0.9 · amax / 7.
4. **NPU matmul:** int4 × int4, accumulated into int16 (`RKNN_INT4_MM_INT4_TO_INT16`). K is split only past 8192, so every LFM3 matmul is a single segment.

**Hardware limits on RK3588:**
- Mixed modes (4-bit weights with 8- or 16-bit activations) are rejected by `librknnrt` 2.3.2 (`RKNPU2-w4a4-story.md`).
- A scale can vary only along the output's rows or columns. Finer granularity along K means more K-segments, each with its own int16 output.

## 1. Which weights cause the damage (end to end)

Method:
- `llama-perplexity` KLD against the CPU Q8_0 logits, wikitext-2, c512 × 8 chunks.
- Model: QAD-Q4_0 on the NPU.
- `RKNPU_EXCLUDE` sends a weight class to the CPU, where it runs exact Q4_0.

| Configuration | KLD | Same top token |
|---|---|---|
| everything on W4A4 | 0.704 | 61.0% |
| everything on the CPU (Q4_0) | 0.159 | 80.9% |
| everything on W8A8 | 0.160 | 81.1% |

| Only this class on W4A4, rest on the CPU | KLD | Added over CPU |
|---|---|---|
| ffn_gate + ffn_up | 0.355 | +0.196 |
| ffn_down | 0.354 | +0.195 |
| shortconv.in_proj | 0.272 | +0.113 |
| attn_output | 0.214 | +0.055 |
| shortconv.out_proj | 0.211 | +0.051 |
| attn_q + attn_k + attn_v | 0.189 | +0.030 |
| token_embd (LM head) | 0.159 | 0: not on W4A4 |

| This class off W4A4, rest on W4A4 | KLD |
|---|---|
| ffn_down | 0.588 |
| ffn_up | 0.599 |
| ffn_gate | 0.601 |
| shortconv.in_proj | 0.644 |
| any attention class | 0.70–0.72 |

**What this shows:** the damage is spread over every class and roughly additive. The FFN carries about 70% of it, in proportion to its share of the weights. No single class, if fixed, takes the model near the CPU.

## 2. Per-matmul error, simulated

**Tools:**
- `dump-acts.cpp` captures the real input of every weight matmul from a CPU Q8_0 prefill: 512 tokens of wikitext-2 test, every 4th token kept.
- `w4a4-sim.cpp` replays the backend's exact scheme on those activations and on the GGUF weights. It reports the relative output error ‖Y − Y_ref‖ / ‖Y_ref‖, where Y_ref = X · W_Q8_0ᵀ.

Averages over all 143 weight matmuls (attn_gate, N = 16, is CPU-only and left out):

| Variant | Error | Note |
|---|---|---|
| CPU, the Q4_0 file (fp activations) | 6.3% | what the CPU gets |
| **NPU W4A4 today** | **15.3%** | 2.4× the CPU |
| only activations int4 (weights from the Q4_0 file, exact) | 11.5% | |
| only weights re-quantized (activations exact) | 11.8% | |
| no Hadamard | 33.6% | the rotation is essential |
| full-length Hadamard (pad K to a power of two) | 15.1% | helps only ffn_down (14.3 → 13.2) |
| weights quantized from the Q8_0 file instead of Q4_0 | 13.9% | the QAD grid is no help once rotated |
| activation clip 0.8 / weight clip 0.85 | 14.7% / 14.7% | small |
| scales per 512 / 256 / 128 / 64 / 32 values of K | 13.7 / 13.1 / 12.5 / 11.9 / 11.6% | each group is one extra NPU output |
| weights only, scale per 32 | 9.2% | |
| activations only, scale per 32 | 9.3% | |

**Overflow.** The largest int16 accumulator over all matmuls was 18,686, against a limit of 32,767. Saturation never triggers.

**Overflow probe.** `int16-overflow-probe.c` runs an int4 matmul on the NPU whose exact results reach ±376,320. Everything past ±32,767 is clamped to the limit, not wrapped. So an overflow would cap large outputs rather than garble them, and it doesn't occur.

### Reading the decomposition

Errors from the two operands add roughly in quadrature (√(11.8² + 11.5²) ≈ 16.5 against 15.3 measured, with the file's own 6.3% counted in both).

**Activations.** Removing the file's own error from the activations-only row leaves about 9.6% from 4-bit activations. For a Gaussian, the best uniform 15–16-level quantizer has an MSE of about 0.0095 σ², which is 9.7% relative. After the Hadamard rotation the activations are close to Gaussian, so the backend is at the bound. The bound is beaten only by adapting the scale locally (9.3% at a scale per 32), which on this NPU means K-segments.

**Weights.** Re-quantization adds about 9.9% over the file. Two reasons:
- The rotation moves the weights off the Q4_0 grid, so the file's careful rounding is lost and they are rounded a second time.
- One scale per row is much coarser than one per 32.

Even with a scale per 32 (9.2%), the result is worse than the file (6.3%), which shows the double rounding. Quantizing from Q8_0 avoids the double rounding and helps (13.9% vs 15.3%).

## 3. Cheap fixes, end to end

KLD (8 chunks) on the board:

| Configuration | KLD |
|---|---|
| W4A4 today (Q4_0 file) | 0.704 |
| W4A4 from the Q8_0 file (`RKNPU_HYBRID=W4A4_HADAMARD`) | 0.683 |
| Q4_0, `RKNPU_A_CLIP=0.8 RKNPU_B_CLIP=0.8` | 0.646 |
| Q4_0, clips 0.8 / 0.85 | 0.752 |
| Q4_0, clips 0.75 / 0.85 | 0.729 |
| Q8_0 source, clips 0.8 / 0.85 | 0.612 |

At best 13% better, and not monotonic: the same clip change helps one source and hurts the other. Not the fix.

## 4. GPTQ (error-compensating weight rounding)

GPTQ quantizes a weight row column by column and pushes each column's rounding error onto the not-yet-quantized columns. It is weighted by the inverse Hessian H = XᵀX of calibration activations (in the rotated basis). The codes and per-row scales keep the NPU's format, so a GPTQ'd tensor runs on the unchanged int4 matmul, at zero runtime cost.

`w4a4-sim.cpp` implements it (`CAL_DIRS`). For K > 4096 it uses a block-diagonal H over the Hadamard blocks.

| blk.6.attn_output (2048 × 2048), in-sample | Round to nearest | GPTQ |
|---|---|---|
| weights only (activations exact) | 15.9% | **7.9%** (CPU Q4_0: 7.6%) |
| full W4A4 | 20.7% | **15.4%** |

**In sample, GPTQ removes the weights' excess completely**, down to the level of the file on the CPU.

**Out of sample** (calibrated on 1,536 tokens of wikitext-2 train, scored on the test text), it gained nothing on `blk.6.ffn_gate` (14.77% vs 14.73%). The calibration was too small: 1,536 rows for a 2,048-dimensional Hessian leaves it rank-deficient. GPTQ normally calibrates on 10⁵ tokens or more. The board's disk filled up at about 3 GB of dumps, so a proper run must accumulate H in memory instead of storing activations.

### GPTQ out of sample, at scale

The follow-up plan (`docs/superpowers/plans/2026-12-01-w4a4-gptq.md`) built the real thing:
- `gptq-w4` accumulates H over 64 × 512 tokens of wikitext-2 train in memory (73 distinct inputs, 2.4 GB) and runs GPTQ per weight;
- the backend loads the result through `RKNPU_W4_CODES`.

Round-to-nearest codes written the same way reproduce today's KLD bit for bit (LFM3 0.704371, Gemma 0.604695), so the plumbing is exact. Each set takes 26 minutes on the board.

**Correction to the in-sample result above.** That figure used 512 calibration rows for a 2,048-dimensional H. With fewer rows than dimensions, GPTQ hides error in directions the samples never visit, so the 15.9% → 7.9% is inflated. The unit test now scores GPTQ on held-out samples (`test-gptq.cpp`).

Per-matmul error on the wikitext-2 **test** activations, which calibration never saw (142 tensors, `results/w4a4/codes-gptq.csv`):

| Codes | Mean error |
|---|---|
| CPU, the Q4_0 file | 6.3% |
| W4A4 today (round to nearest, Q4_0 source) | 15.3% |
| round to nearest, Q8_0 source | 13.9% |
| GPTQ, Q4_0 source | 13.9% |
| **GPTQ, Q8_0 source** | **12.4%** |

| Class | Today | GPTQ Q4_0 source | GPTQ Q8_0 source |
|---|---|---|---|
| attn_q | 15.9 | 13.4 | 11.6 |
| attn_k | 14.2 | 12.1 | 10.3 |
| attn_v | 18.6 | 15.7 | 13.5 |
| attn_output | 16.2 | **18.0** | **17.0** |
| shortconv.in_proj | 12.8 | 11.1 | 9.8 |
| shortconv.out_proj | 11.1 | **12.2** | 11.1 |
| ffn_gate | 13.8 | 12.3 | 10.9 |
| ffn_up | 19.7 | 17.5 | 15.5 |
| ffn_down | 14.3 | 12.8 | 11.6 |

**What this shows:**
- GPTQ from the Q8_0 weights removes about 2.9 of the 9 points between the NPU and the CPU, and does better than rounding from Q8_0 alone (13.9%).
- It makes `attn_output` worse and leaves `shortconv.out_proj` even. 15 tensors end up more than 0.5 points worse than today (worst: `blk.15.shortconv.out_proj`, +1.6).
- Those two classes take the output of a mixing step (attention, the short convolution) as input. Their calibration Hessian evidently does not carry over to new text at 1% damping.

The plan's offline gate required both a mean ≤ 14.3% (met) and no tensor worse by more than 0.5 points (not met). By the plan's rule, the end-to-end measurement (KLD, HellaSwag, speed) was not run.

**Options from here:**
- **Class choice on validation text:** GPTQ for the seven classes that improve, rounding for `attn_output` and `shortconv.out_proj`. To stay honest, the choice must be made on a third text, `wiki.valid.raw`, not on the test text.
- **Higher damping** (e.g. 10%) for the two failing classes, also checked on validation text.
- **End to end with the set as it is:** the mean improvement may well outweigh the two classes. Only KLD can tell.

## Next step, if worth pursuing

**1. GPTQ end to end:**
- Accumulate H = XᵀX per matmul input over about 32k tokens of calibration text, in memory, during a CPU prefill.
- Run GPTQ per weight in its rotated basis.
- Write the int4 codes and per-row scales (about 0.85 GB for LFM3-1.7B).
- Teach the backend's packing loop to load those codes instead of rounding (`RKNPU_W4_CODES=<dir>`).

The NPU code and runtime cost don't change. This measures how much of the 0.70 → 0.16 KLD gap the weights account for. Expected from the simulation: the per-matmul error falls from 15.3% toward 11.5%. This needs disk space on the board; it currently has 0.7 GB free.

**2. Finer activation scales**, a scale per 512 values along K:
- the error falls from 15.3% to 13.7%;
- costs 4 K-segments, so 4× the int16 output to dequantize on 2048-wide matmuls;
- dequantization is already about 31% of prefill time.

Worth measuring only after step 1.

**3. Mixed precision:** the NPU modes are per tensor, so 8-bit can go where it buys the most per unit of speed. From section 1, keeping `ffn_down` on W8A8 alone takes KLD from 0.70 to 0.59. Its speed cost is unmeasured.

**The real fix: a model trained for this format.** QAD for the NPU's scheme (rotation + int4 per row + int4 activations) would be the analogue of what LiquidAI did for Q4_0. It needs training, not inference work.
