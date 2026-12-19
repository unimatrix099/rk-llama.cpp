# Why LFM3 loses accuracy on the NPU's 4-bit path, and what could fix it

**Question.** On the RK3588 NPU, LFM3-1.7B runs at 778 t/s prefill on the 4-bit path (W4A4) against 347 t/s on the 8-bit path (W8A8). But W4A4 costs 11.5 HellaSwag points (41.25 vs 52.8 for the CPU's Q4_0). Is that a mathematical limit of 4-bit, or an implementation problem?

**Answer.** Both, about half each:

- **Activations: a mathematical limit.** The NPU's int4 mode needs the activations in 4 bits too. After the Hadamard rotation they are close to Gaussian, and a uniform 16-level quantizer of a Gaussian has about 10% relative error at best. The backend is already there (measured 9.6%). Finer scale groups can beat the bound slightly, but each group is an extra NPU output to dequantize on the CPU.
- **Weights: an implementation problem.** The QAD-Q4_0 file was trained for the CPU's format: one scale per 32 weights, and 8-bit activations. The backend rotates those weights and rounds them again to one scale per row, which discards that training and adds about as much error as the activations do. GPTQ rounding removes this excess on calibration data; out-of-sample confirmation needs a larger calibration set (see *GPTQ*).
- **Ruled out:**
  - accumulator overflow: never happens on real activations, and the hardware saturates rather than wrapping;
  - a single bad layer: the damage is spread across every weight class;
  - clip retuning: helps by up to 13% and is noisy.

**Measured fix.** GPTQ-rounded weights cut KLD from 0.704 to 0.440, closing 48% of the gap to the CPU's 0.159. They are made offline from the Q8_0 weights and loaded through `RKNPU_W4_CODES`, at unchanged NPU speed. On larger paired runs, HellaSwag rises by 3.1 points (41.57 to 44.70 on 3000 tasks, McNemar p = 7e-6) and WinoGrande does not change (54.78 vs 54.62 on all 1267 tasks, p = 0.96); the WinoGrande drop seen on 500 tasks was noise. The 4-bit path stays well short of the CPU (52.8 / 61.6) and of 8-bit compute on the same file (50.75 / 60.4). See *GPTQ end to end*.

**Where this leaves the 4-bit path** (LFM3-1.7B QAD-Q4_0 file, board; speeds from the 2026-12-02 session, clocks not pinned):

| Configuration | Environment | KLD | HellaSwag | pp512 / tg32 t/s |
|---|---|---|---|---|
| 4-bit, round to nearest (before this work) | none | 0.704 | 41.57 (3000) | 743 / 23.7 |
| **4-bit + GPTQ** (speed) | `RKNPU_W4_CODES=<dir>` | 0.440 | 44.70 (3000) | 764 / 24.0 |
| 4-bit + GPTQ, ffn_down on 8-bit (middle) | `RKNPU_W4_CODES=<dir> RKNPU_W8A8_NAMES=ffn_down` | 0.322 | not measured | 418 / 21.3 |
| **8-bit compute** (accuracy) | `RKNPU_HYBRID=W8A8_STANDARD` | 0.160 | 50.75 (400) | 331 / 15.5 |
| CPU, Q4_0 | (upstream build) | 0.159 | 52.8 (400) | 103 / 21.0 |

Tried and rejected: finer activation scales (`RKNPU_W4A4_KSEG`), see *Finer activation scales*.

All measurements: Orange Pi 5 Ultra, LFM3-1.7B; sections 1-4 on `feat/lfm3-npu` at `f5f6b2b`, later sections on the commits they name. The tools are in `docs/backend/rknpu2-w4a4-sim/`.

## Reading the KLD numbers

Every table here uses KLD, measured by `llama-perplexity --kl-divergence`:

- **What it is.** At each token position, both models give a probability distribution over the next token. KLD is the Kullback-Leibler divergence of the tested model's distribution from the reference's, `sum_t P_ref(t) * ln(P_ref(t) / P_test(t))`, averaged over all positions. The unit is nats.
- **The reference** is the CPU running the Q8_0 file (`ref-q8-cpu-8ch.bin`). Q8_0 is close to the original weights, so the reference stands in for the full-precision model.
- **The text** is wikitext-2 test, 8 chunks of 512 tokens (`c512 x 8`). In each chunk only the second half is scored, so every position has at least 256 tokens of context: about 2040 positions in all.
- **0 means identical** predictions. It grows when the tested model puts less probability on the tokens the reference thinks likely. KLD is not an accuracy: it measures how far the model drifted from the reference, whether or not the reference was right.
- **A feel for the size.** `exp(KLD)` is, roughly, how many times less probability the tested model gives, on average (geometric mean), to what the reference predicts: 0.16 is a factor of 1.17, 0.44 of 1.55, 0.704 of 2.02.
- **Same top token** is the plain-language companion: the share of positions where both models pick the same most likely token. On this text, KLD 0.03 goes with 92% agreement, 0.16 with 81%, 0.70 with 61%.

**Anchors on this scale (LFM3-1.7B, c512 x 8 unless noted):**

| KLD | What has that much drift |
|---|---|
| 0.000 | the reference itself |
| 0.031 | the Q8_0 file run on the NPU's 8-bit path (c512 x 4; guard test) |
| 0.159 | the QAD-Q4_0 file on the CPU: the cost of the 4-bit file itself |
| 0.160 | the QAD-Q4_0 file on the NPU's 8-bit path: no loss beyond the file |
| 0.322 | 4-bit + GPTQ, ffn_down on 8-bit |
| 0.440 | 4-bit + GPTQ |
| 0.704 | 4-bit, round to nearest |

So the numbers above 0.16 are the NPU's 4-bit compute adding to what the 4-bit file already costs: 0.54 nats before this work, 0.28 with GPTQ, 0.16 with ffn_down also on 8-bit.

**How precise it is:**
- **The same configuration reproduces exactly** (0.704371 to six decimals across builds and days), so differences are never run-to-run noise.
- **The text is a sample.** The standard error that llama-perplexity prints for these runs is about 0.02-0.03. A difference under about 0.05 could reverse on other text; the same text for every configuration makes comparisons tighter than that, but not exact.
- **Chunk counts differ between documents.** `npu.md` and the engineering record use c512 x 4 (CPU Q4_0: 0.125); this document uses c512 x 8 (CPU Q4_0: 0.159). Compare numbers only within one protocol.
- **One bias.** The GPTQ codes are made from the Q8_0 weights, and the reference is the Q8_0 model, so part of GPTQ's KLD gain is moving toward the reference model (see *GPTQ end to end*). The paired HellaSwag result does not have this bias.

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
- `gptq-w4` accumulates H over 64 × 512 tokens of wikitext-2 train in memory and runs GPTQ per weight;
- the backend loads the result through `RKNPU_W4_CODES`.

Round-to-nearest codes written the same way reproduce today's KLD bit for bit (LFM3 0.704371, Gemma 0.604695), so the plumbing is exact. A set takes 29 minutes on the board.

**The codes are checked against the exact weights:**
- Each file carries a hash of the target GGUF tensor's bytes. Codes made for other weights are ignored with a warning, even when every name and shape matches.
- LFM3-VL-2B, whose decoder is fine-tuned from LFM3-1.7B, rejects all 142 of 1.7B's codes and keeps its normal perplexity. Without the check it loaded them and its perplexity went from 69.5 to 15,665.

**Two corrections to earlier results:**
- *The in-sample figure above is inflated.* It used 512 calibration rows for a 2,048-dimensional H, which lets GPTQ hide error in directions the samples never visit. The unit test now scores GPTQ on held-out samples (`test-gptq.cpp`).
- *The first at-scale run had a calibration bug.* It keyed H by the input tensor's name, and LFM3's attention and short-convolution outputs are unnamed reshapes, all called `" (reshaped)"`. So all 24 `attn_output` and `shortconv.out_proj` weights shared one Hessian, from the first layer that ran. In that run GPTQ seemed to fail on exactly those two classes, and a mixed set (rounding for them) reached KLD 0.474. Keying by layer + name gives 96 distinct inputs instead of 73, and the "failure" disappears.

Per-matmul error after the fix: 142 tensors, scored on validation (`wiki.valid.raw`) and test (`wiki.test.raw`) activations, neither used for calibration (`results/w4a4/codes-valid.csv`, `codes-test.csv`).

| Codes | Validation | Test |
|---|---|---|
| CPU, the Q4_0 file | | 6.3% |
| W4A4 today (round to nearest, Q4_0 source) | 15.2% | 15.3% |
| round to nearest, Q8_0 source | 13.8% | 13.9% |
| **GPTQ, Q8_0 source** | **11.7%** | **11.6%** |

| Class (test) | Today | GPTQ Q8_0 source |
|---|---|---|
| attn_q | 15.9 | 11.6 |
| attn_k | 14.2 | 10.3 |
| attn_v | 18.6 | 13.5 |
| attn_output | 16.2 | 11.5 |
| shortconv.in_proj | 12.8 | 9.8 |
| shortconv.out_proj | 11.1 | 7.8 |
| ffn_gate | 13.8 | 10.9 |
| ffn_up | 19.7 | 15.5 |
| ffn_down | 14.3 | 11.6 |

Every tensor improves; the least-improved still gains 1.3 points. GPTQ from the Q4_0 weights was only measured with the calibration bug (13.9%), and it was clearly weaker than the Q8_0 source.

## GPTQ end to end

Board, `feat/w4a4-gptq`. Model: LFM3-1.7B QAD-Q4_0 on the NPU's W4A4 path. The weight codes come from `RKNPU_W4_CODES`; everything else is unchanged. Today's path and the GPTQ path were measured on the same build, in the same session.

| Weight codes | KLD (c512 × 8) | HellaSwag 400 | WinoGrande 500 | pp512 / tg32 t/s |
|---|---|---|---|---|
| today (round to nearest, Q4_0) | 0.704 | 40.75 | 55.4 | 773.8 / 24.81 |
| round to nearest, Q8_0 | 0.626 | | | |
| **GPTQ, Q8_0** | **0.440** | **44.25** | 52.0 | 772.2 / 24.76 |
| *8-bit compute, Q4_0 file (q4-w8a8)* | *0.126 (4 chunks)* | *50.75* | *60.4* | *345.9 / 16.35* |
| *CPU, Q4_0 file* | *0.159* | *52.8* | *61.6* | *103.2 / 21.0* |

The q4-w8a8 and CPU task scores are from the quantization matrix (`npu.md`), on an earlier build. Raw: `results/w4a4/gptq-*.txt`.

**What this shows:**
- **Speed is unchanged.** The NPU work is identical; only the weight codes differ.
- **KLD falls from 0.704 to 0.440**, 48% of the gap to the CPU.
- **Caveat on that KLD.** The reference is the CPU's Q8_0 logits, and these codes are made from the Q8_0 weights. For the 142 matmuls the QAD-Q4_0 weights are not used at all, only their file for everything else. Part of the gain is therefore moving toward the reference model: rounding from Q8_0 alone already gives 0.626.
- **HellaSwag +3.5, WinoGrande −3.4 at these sizes.** Neither is significant on 400 / 500 tasks. The paired runs below settle both.
- **The cost:** a 29-minute offline calibration per model, and 0.7 GB of codes on disk per set.

**Conclusion.** The weights' share of the loss was largely an implementation artefact, and GPTQ fixes much of it at no runtime cost. What remains is the 4-bit activations, the mathematical limit from section 2. The 4-bit path stays a speed option, and 8-bit compute on the Q4_0 file remains the configuration for accuracy:
- **4-bit compute + GPTQ:** 2.2× the prefill and 1.5× the decode of 8-bit compute;
- **8-bit compute on the Q4_0 file:** 50.75 / 60.4, near the CPU.

### Paired task evaluation

Board, 2026-12-02, same build and codes as above. Each task is scored by both runs, and the McNemar test counts only the tasks the two runs disagree on (`paired-tasks.py`). HellaSwag uses a fixed 3000-task subset (llama.cpp's seeded selection, identical for both runs): the full 10042 tasks would take 4.5 hours per run.

| Task | Without GPTQ | GPTQ | Only without right | Only GPTQ right | McNemar p |
|---|---|---|---|---|---|
| HellaSwag, 3000 tasks | 41.57 | **44.70** | 170 | 264 | 7e-6 |
| WinoGrande, all 1267 | 54.78 | 54.62 | 248 | 246 | 0.96 |

Raw: `results/w4a4/tasks-paired.txt`.

- **HellaSwag gains 3.1 points, and the gain is real.** GPTQ wins 264 of the 434 tasks where the runs disagree.
- **WinoGrande does not change.** The 500-task drop (55.4 to 52.0) was noise; on the full set the disagreements split evenly.
- **The 4-bit path is still far from the CPU** (52.8 / 61.6) and from 8-bit compute on the same file (50.75 / 60.4).

## Finer activation scales (measured: not worth it)

`RKNPU_W4A4_KSEG=<n>` splits every W4A4 matmul into K-segments of n values. Each segment is its own NPU matmul, so activations and weights get one scale per n values along K; the int16 outputs are dequantized and summed on the CPU. Board, 2026-12-02 (after a power outage the clocks were back on the default ondemand governors: absolute speeds are about 4% under the pinned-clock numbers elsewhere, comparisons within the table hold), same build, round-to-nearest weights (no GPTQ codes: they are made for one segment per row and are rejected with a "K segment mismatch" warning).

| `RKNPU_W4A4_KSEG` | KLD (c512 x 8) | pp512 / tg32 t/s |
|---|---|---|
| unset (today) | 0.704 | 743.0 / 23.71 |
| 2048 | 0.686 | 659.8 / 22.02 |
| 1024 | 0.743 | 406.8 / 17.93 |
| 512 | 0.623 | 256.9 / 12.89 |

Raw: `results/w4a4/kseg-speed-kld.txt`. With the variable unset, KLD is bit-identical to before (0.704371).

**What this shows:**
- **The speed cost is large.** Prefill falls to 55% at 1024 and 35% at 512. Each extra segment is another NPU dispatch plus another int16 output to dequantize, and segmented matmuls lose the fused FFN and deferred paths.
- **The accuracy gain is small and not monotonic.** At 512 KLD falls by 0.08, less than GPTQ gives at no cost (0.26). At 1024 it is worse than today; the standard error of these KLDs is about 0.025, so 2048 and 1024 are within noise of today. The clip factors (0.9 / 0.93) were tuned for full rows and are not re-tuned here.
- **512 is dominated.** At 257 t/s it is slower than 8-bit compute on the same file (346 t/s), which has KLD 0.126.

**Conclusion.** Finer activation scales are not a useful trade on this NPU: the hardware only gives one scale per matmul row, and buying more scales with more matmuls costs more speed than switching to 8-bit compute.

## Mixed precision (measured)

`RKNPU_W8A8_NAMES=<substr>,...` runs the weights whose name contains a substring on W8A8_STANDARD; the rest stay on W4A4, here with the GPTQ codes. Board, 2026-12-02 (after a power outage the clocks were back on the default ondemand governors: absolute speeds are about 4% under the pinned-clock numbers elsewhere, comparisons within the table hold), same build, same session. Checks: with the variable unset, KLD is bit-identical to before (0.704371); naming every weight gives exactly the KLD of `RKNPU_HYBRID=W8A8_STANDARD` (0.160033).

| On W8A8 (rest: W4A4 + GPTQ) | KLD (c512 x 8) | pp512 / tg32 t/s |
|---|---|---|
| nothing | 0.440 | 764.3 / 23.99 |
| ffn_down | **0.322** | 417.7 / 21.32 |
| ffn_down, shortconv.in_proj | 0.381 | 404.4 / 19.81 |
| all FFN (gate, up, down) | 0.237 | 347.1 / 16.70 |
| everything (q4-w8a8, no GPTQ needed) | 0.160 | 331.0 / 15.49 |

Raw: `results/w4a4/mixed-precision.txt`.

**What this shows:**
- **ffn_down alone costs 45% of prefill.** It is the widest matmul (K = 7680), and on W8A8 it takes about as long as the rest of the model on W4A4. Decode loses only 11%.
- **All FFN on W8A8 is dominated.** It is barely faster than everything on W8A8 (347 vs 331 t/s prefill) and much less accurate (0.237 vs 0.160).
- **shortconv.in_proj on W8A8 helps little,** and with ffn_down it measured worse than ffn_down alone. Without GPTQ it helps (ffn_down 0.596, with in_proj 0.523), so the 0.381 is an interaction on this text, not a trend. KLD here is deterministic but sampled over 8 chunks of text, with a standard error of about 0.025.
- **One useful middle point:** GPTQ + ffn_down on W8A8 has half of GPTQ's KLD gap to 8-bit compute, at 1.26x its prefill and 1.38x its decode.

**Conclusion.** Mixed precision gives a middle configuration, not a better one: the accuracy that matters costs most of the 4-bit speed, because the most sensitive class is also the most expensive one. The choice stays between 4-bit compute + GPTQ (speed) and 8-bit compute on the Q4_0 file (accuracy), with GPTQ + ffn_down on W8A8 between them.

## Next steps, if worth pursuing

1. ~~**Finer activation scales**~~ - measured, not worth it (see *Finer activation scales*): 512-value segments cost 65% of prefill for a KLD gain smaller than GPTQ's.
2. ~~**A larger task evaluation**~~ - done (see *Paired task evaluation*): HellaSwag +3.1 (p = 7e-6), WinoGrande unchanged.
3. ~~**Mixed precision**~~ - measured (see *Mixed precision*): ffn_down on W8A8 takes GPTQ's KLD from 0.440 to 0.322 but costs 45% of prefill.
4. **Training for the format:** QAD for the NPU's scheme (rotation, int4 per row, int4 activations) remains the real fix for the activation share. Options, Unsloth QAT and a plan: [`qat-options.md`](qat-options.md).

**Reproducing the GPTQ set** (on the board, from `~/rk-llama.cpp-lfm3`; the build command is in the header of `gptq-w4.cpp`):

```
gptq-w4 ~/models/lfm3/LFM3-1.7B-Q8_0.gguf ~/w4codes/gptq-q8 --gptq --target ~/models/lfm3/LFM3-1.7B-QAD-Q4_0.gguf \
        --calib-model ~/models/lfm3/LFM3-1.7B-Q8_0.gguf --calib-text ~/wikitext-2-raw/wiki.train.raw --chunks 64
RKNPU_W4_CODES=~/w4codes/gptq-q8 llama-server -m ~/models/lfm3/LFM3-1.7B-QAD-Q4_0.gguf ...
```
