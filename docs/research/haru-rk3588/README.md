# Haru-4B on the RK3588 (CPU and NPU)

Measured 2026-12-20 on the Orange Pi 5 Ultra (16 GB), four A76 cores (`taskset -c 4-7`), clocks on `ondemand`.

Haru-4B is a full-duplex speech-to-speech model (Qwen3.5-4B text backbone, VibeVoice codec, MeanFlow audio head).
It hears and speaks one 133 ms frame per step, so a live conversation needs every step under 133 ms. Its GGUF
files load only in [speech.cpp](https://github.com/nyosegawa/speech.cpp), not in llama.cpp.

## Status and plan (2026-12-22)

| | Step | Real-time factor | State |
|---|---|---|---|
| CPU, stock speech.cpp | 607 ms | 0.22x | measured |
| 8-bit NPU (`npu2.env`) | 374 ms | 0.35x | working, audio checked (WER 16.5%) |
| 4-bit GPTQ text model on the NPU, fp16 codec on the NPU (`w4all.env`) | 284 ms | 0.47x | working; audio checked without the codec on the NPU (`w4full.env`, WER 14.4%) |
| plus the codec on its own threads and 8-bit codec MLPs (`w4pipe.env`) | **200 ms** | **0.67x** | working; WER 20.2% over 12 runs (short replies wrong, long ones match). 211 ms before the single-thread activation preparation of 2026-12-23 |
| Target | 133 ms | 1.0x | not reached |

Decision (user, 2026-12-22): go for 1.0x, knowing the expected landing was 0.85-0.95x with no margin. That
expectation was too optimistic: the measured landing is 0.67x. The limit is the board's memory bandwidth, shown
directly in [Step 5](#step-5-what-the-limit-is-2026-12-23---memory-bandwidth).

State of the plan:

| # | Item | State |
|---|---|---|
| 1 | Logits beside the head (split graph, second CPU backend) | tried, no gain, reverted |
| 1b | Smaller logits vocabulary (`HARU_VOCAB=corpus:`) | done: model stage 147 to 136 ms |
| 2 | Digit pipelines' activation preparation on the OpenMP team | done: model stage 136 to 129 ms, bit-identical |
| 3 | The codec on its own threads (`HARU_PIPELINE=1`) | done: step 284 to 211 ms |
| 4 | Shorter text-model chain | done: activation preparation on one thread with NEON, step 211 to 200 ms, bit-identical. Sharing one preparation between matrices with the same input is no longer worth a GPTQ rerun (about 1 ms left to gain) |
| 5 | Settle quality (larger evaluation) | done for the audio check: 24 more runs each (seeds 4-9), WER 28.4% for `w4pipe` and 23.7% for `w4full` (`scripts/e2e2-results-big.tsv`); see Step 5 |
| 6 | The codec MLPs off the NPU, on an int8 CPU kernel (`RKNPU_CPU_NAMES`) | done: bit-identical to the NPU's result, 39 GMAC/s on one core; the step does not change (197-201 ms), because the NPU was not what the codec and the text model compete for |

## Result

| Configuration | Step | Real-time factor | Audio matches text |
|---|---|---|---|
| CPU, stock speech.cpp 0.20.0 | 607 ms | 0.22x | yes |
| CPU, `GGML_LLAMAFILE=ON` + NEON GELU | 527 ms | 0.25x | yes |
| NPU, all matrices W8A8_HADAMARD (`npu.env`) | 372 ms | 0.36x | no, audio is gibberish |
| NPU, `npu2.env` (blk.0-3 ffn_gate/ffn_up on CPU) | 374 ms | 0.35x | yes |
| CPU, Haru-4B-Q4_K.gguf | 475 ms | 0.28x | no (broken against Q8_0) |

It works on the NPU but is 2.8x too slow for live use. The NPU's matrix products already move about 29 GB/s of
weights, which is the board's memory bandwidth, so the language model alone (3.8 GB at 8 bits) cannot go under
about 140 ms a step.

## What was done

- speech.cpp builds on aarch64 from source. `-DGGML_LLAMAFILE=ON` enables ggml's optimized matrix kernels.
- The rknpu2 backend of this repository (`ggml/src/ggml-rknpu2`) compiles unchanged inside speech.cpp's ggml fork
  (nyosegawa/ggml 2e03212). Integration: `patches/ggml-2e03212-rknpu-integration.patch` (CMake, registration,
  per-operation profiler `GGML_OP_PROF=1`, NEON GELU-erf).
- `patches/ggml-rknpu2-name-pipelines.patch` adds `RKNPU_NAME_PIPELINES=substr=PIPELINE,...` to the backend.
- `patches/speech.cpp-0.20.0-rknpu.patch` (on speech.cpp d3eba60): `SPEECH_RKNPU=<regex of tensor names>` places
  those matrices on the NPU and splits each graph between NPU and CPU with a ggml scheduler; `HARU_DUMP` /
  `HARU_FORCE` dump frames and teacher-force a run on another run's tokens and latents.

Build: copy `ggml/src/ggml-rknpu2` into `speech.cpp/ggml/src/`, apply the three patches, then
`cmake -B build -DGGML_RKNPU2=ON -DGGML_LLAMAFILE=ON && cmake --build build -j4`.

Run on the NPU: `ulimit -n 65536; set -a; . scripts/npu2.env; set +a; speech talk Haru-4B-Q8_0.gguf --device cpu ...`

## Per-step profile (`npu2.env`, about 374 ms)

| Part | Time |
|---|---|
| NPU matrix products (LM, head, codec MLPs) | about 230 ms |
| Logits (`token_embd`, 675 MB, CPU) | 34 ms |
| Attention products over the cache (CPU) | 18 ms |
| Activations (CPU) | 18 ms |
| Codec convolutions, norms, copies (CPU) | about 55 ms |
| Gated DeltaNet and the rest | about 20 ms |

## What the NPU's 230 ms is

Measured with `RKNPU_PROFILE=1` on three configurations (`lm2.env`, `lm2head.env`, `npu2.env`), 121 frames each;
each group is the difference between two runs.

| Group | Products per step | Weights read per step | NPU format | Time per step | Rate |
|---|---|---|---|---|---|
| Language model | 200 | 3.59 GB | int8 x int8 | 134 ms (128 ms inside the NPU call) | 28 GB/s |
| Audio head | 18 | 0.33 GB | int8 x int8 | 13 ms | 27 GB/s |
| Codec MLPs (encoder + decoder) | 104 | 1.21 GB | fp16 x fp16 | 82 ms (64 ms inside the NPU call) | 19 GB/s |
| **Total** | **322** | **5.1 GB** | | **229 ms** | |

The language model's share by weight bytes (estimated from the byte share, not measured separately): FFN gate/up of
layers 4-31 1.40 GB (about 52 ms), FFN down 0.80 GB (about 30 ms), Gated DeltaNet projections 1.07 GB (about 40 ms),
attention projections 0.31 GB (about 12 ms).

Why it takes this long:

- Every step is one token, so every product is a matrix times a single column. Such a product does almost no
  arithmetic per byte: its cost is reading the whole matrix from RAM once. The step reads 5.1 GB of weights.
- The board's memory delivers about 22-29 GB/s. The language model and head already run at 27-28 GB/s, so they are
  at that limit and a faster NPU would not help. Only fewer bytes would (4-bit), and 4-bit breaks this model.
- The NPU's speed advantage is in batched products (many columns), which a streaming model never has.
- The codec MLPs are different: 104 small products, some over up to 3200 columns. They run at 19 GB/s, paying about
  0.6 ms of fixed cost per NPU call and 18 ms a step of float32/float16 conversion on the CPU.
- CPU preparation around the NPU calls (Hadamard rotation, int8 quantization of the input, de-quantization of the
  result) is about 6 ms a step for the language model.

## Quantization used (`npu2.env`)

| Part | In the GGUF file | As computed |
|---|---|---|
| Language model matrices on the NPU (all but the eight below) | Q8_0 | NPU `W8A8_HADAMARD`: int8 weights x int8 activations |
| FFN gate/up of layers 0-3 | Q8_0 | CPU, ggml Q8_0 kernel |
| Audio head matrices | F16 | NPU `W8A8_HADAMARD` |
| Codec MLP matrices (`fc1`, `fc2`) | F16 | NPU `W16A16_STANDARD`: fp16 x fp16 |
| Logits / embedding table (`token_embd`) | Q8_0 | CPU, ggml Q8_0 kernel |
| Codec convolutions, down/up-sampling, small projections | F16 / F32 | CPU |

`W8A8_HADAMARD` does not run the file's Q8_0 numbers directly. At load the backend turns each matrix back into
float32, applies a randomized Hadamard rotation, and quantizes it again to int8 in the NPU's own layout. At run time
it applies the same rotation to the input, quantizes the input to int8 with one scale, runs the integer product on
the NPU, and converts the int32 result back to float32. The rotation spreads outlier channels so that a single 8-bit
scale loses less; without it (`W8A8_STANDARD`) the model's hidden state falls to a cosine of 0.60 against the CPU.

The model file is Haru-4B-Q8_0.gguf throughout; its author reports that the smaller files drift and that Q4_K breaks.

## Accuracy

Teacher-forced against the CPU run (`scripts/exp.sh`, 122 frames). Noise floor is a CPU run that differs only by
the 1.5e-7 erf approximation: the model amplifies tiny differences through its recurrent states.

| Configuration | KLD | Hidden cosine | Latent relative error |
|---|---|---|---|
| Noise floor | 0.003 | 0.998 | 0.21 |
| W8A8_STANDARD, all LM matrices | 0.59 | 0.60 | 0.52 |
| W8A8_HADAMARD, all LM matrices | 0.024 | 0.85 | 0.32 |
| W8A8_HADAMARD, blk.0-3 gate/up on CPU (`lm2.env`) | 0.006 | 0.990 | 0.25 |
| `npu2.env` (plus head 8-bit, codec MLPs fp16) | 0.005 | 0.984 | 0.32 |
| W4A4_HADAMARD | 3.8 | 0.03 | NaN |
| W16A16_STANDARD, all LM matrices | 0.005 | 0.982 | 0.36 (slower than CPU) |

Only the FFN gate/up matrices of layers 0-3 are sensitive to 8-bit activations; gate/up of layers 4-31 on the NPU
stay at the noise floor. Any 4-bit share (attention + DeltaNet, or ffn_down) breaks the output.

Text against audio (`scripts/e2e2.sh`: 4 questions x 3 seeds, reply audio transcribed by qwen3-asr-0.6b, word
error rate of the transcript against the text the model wrote):

| Configuration | WER |
|---|---|
| CPU | 67.7% |
| NPU, `lm2head.env` | 24.3% |
| NPU, `npu2.env` | 16.5% |
| NPU, all 8-bit (`npu.env`) | 63.4% |

The CPU figure is inflated: in several CPU runs the model spoke extra words it did not write, or wrote nothing,
which this metric counts as errors although the speech is clear. In the all-8-bit NPU runs the speech itself is
unintelligible. The base model is erratic either way (it is a pretrained base model, not an assistant).

## Can it reach real time? (investigation, 2026-12-21)

Short answer: not with anything that exists today. A path exists on paper that lands at about 130-150 ms a step
(0.9-1.0x), and it needs four pieces of new work, the first of which decides everything.

### What was measured

| Question | Result |
|---|---|
| Memory clock | `dmc` already runs at its maximum, 2400 MHz, under load. No headroom there. |
| NPU read rate (`scripts/mmbench.c`) | About 10 GB/s per NPU core, 29 GB/s with all three. Float16, int8 and int4 all read at the same rate, so time is proportional to weight bytes. |
| NPU cores in different IOMMU domains | They run one after another (10 GB/s total). The three segments of a matrix must share a domain. |
| CPU and NPU reading at once | CPU alone 21.5 GB/s, NPU alone 28-29 GB/s; together about 23.5 + 12 = 36 GB/s. Concurrency buys about 25%. |
| Mixed NPU modes (float16 x int4, int8 x int4, float16 x int8) | "unsupported in this platform" (librknnrt 2.3.2). Only int4 x int4 gives 4-bit weights. |
| int4 x int4 with M = 1..8 activation rows, native A/C layout | 0.42 ms for every M (int8: 0.81 ms). Extra activation rows are free. |
| Ready-made Q4_K file on the CPU | Model stage 224 ms (Q8_0: 277 ms): the CPU's 4-bit kernel is compute-bound, not faster in proportion. Hidden cosine 0.21 against Q8_0, KLD 1.34: broken, as its author says. |
| 4-bit weights by rounding, emulated (`RKNPU_W_SIM_BITS=4`, rotated, 8-bit activations) | All LM matrices: NaN. Layers 4-27 only: hidden cosine 0.86, the level at which the audio was gibberish. 5-bit: 0.61 (all). 6-bit: 0.97 (all). |

Community builds (not verified here) agree: afanasjev/Haru-4B-W4A16-Marlin reports KL 1.02 for uncalibrated 4-bit
weights and 0.008 after GPTQ on captured session inputs, with 16-bit activations, layer 0's DeltaNet and layer 31 left
unquantized; its "FP8 W8A8" row is KL 0.85, the same 8-bit-activation failure found here.
Twu31/Haru-4B-MLP-GPTQ-W4A16-G32-Lab and groxaxo/Haru-4B-MLX-oQ5-Selective report the same pattern (first four
layers' gate/up and the last four layers are the sensitive ones).

### The path, and its budget

1. **GPTQ 4-bit weights for the language model**, calibrated on Haru's own session activations. Without it nothing
   below matters. This repository's `gptq-w4` tool and `RKNPU_W4_CODES` loader do this for llama.cpp models; Haru
   needs the activation capture added to speech.cpp. Risk: the audio latents are more fragile than the text.
2. **4-bit weights with full-precision activations on the NPU.** Split each activation into two or three 4-bit
   digits and run them as rows of one int4 x int4 product (a = 16 hi + lo). Measured cost: none. This gives
   W4A8 or W4A12 where the hardware only offers W4A4, and removes the reason layers 0-3 had to stay on the CPU.
3. **Fewer bytes elsewhere:** logits over only the tokens of the conversation's language (675 MB to roughly 100 MB,
   34 ms to about 5 ms); codec MLPs in int8 (1.2 GB to 0.6 GB; quality unknown).
4. **Overlap:** decode the previous frame and encode the next one on the CPU while the NPU runs the language model
   (adds one frame, 133 ms, of latency).

| Part, best case | Time |
|---|---|
| Language model on the NPU, 4-bit (1.8 GB) plus the sensitive layers at 8-bit | about 72 ms |
| CPU work between the NPU products (DeltaNet, attention, norms, activations) | about 45 ms |
| Audio head (8-bit) | 12 ms |
| Logits, pruned | about 5 ms |
| **Step, with the codec fully overlapped** | **about 134 ms** |

That is the frame budget with no margin, and it assumes the codec (about 160 ms of work today) fits beside it on the
remaining CPU cores and NPU time. A realistic outcome is 0.8-1.0x. It would not hold up as a live conversation,
which needs steady headroom, but it could be close.

Not possible at all: an 8-bit language model in real time (3.6 GB at 29-36 GB/s is 100-125 ms before any CPU work),
and any existing smaller file.

## Step 1 of the real-time path: GPTQ 4-bit weights (2026-12-22) - passed

4-bit weights made with GPTQ keep Haru's speech intelligible, where 4-bit by rounding gives NaN.

| Configuration (`lm2` placement: layers 0-3 gate/up on the CPU) | KLD | Hidden cosine | Latent error | Text-vs-audio WER |
|---|---|---|---|---|
| Noise floor | 0.003 | 0.998 | 0.21 | |
| 8-bit weights, 8-bit activations | 0.006 | 0.990 | 0.25 | 24.3% (`lm2head`), 16.5% (`npu2`) |
| **4-bit GPTQ weights, 8-bit activations** (`w4head.env`) | **0.013** | **0.937** | **0.32** | **21.9%** |
| 4-bit rounded weights, 8-bit activations | NaN | 0.15 | NaN | |
| 8-bit everywhere including layers 0-3 gate/up (`npu.env`) | 0.024 | 0.85 | 0.32 | 63.4% (gibberish) |

The WER is 4 questions x 3 seeds (`scripts/e2e2-results-w4.tsv`): a small sample, and no one has listened to the
audio. The weights are computed as 4-bit here, but still run through the 8-bit pipeline (emulation,
`RKNPU_W4_CODES_SIM=1`), so this step proves accuracy only; it is no faster.

How it was made:

1. `scripts/make_calib_audio.py`: 18 sessions of FLEURS read speech with silences (8 English, 2 each of Portuguese,
   German, French, Chinese, Japanese; Spanish, Russian and Korean could not be fetched), 560 s, 4,190 frames.
2. `scripts/capture_calib.sh` with `HARU_CAPTURE` (in the speech.cpp patch): the float32 inputs of every text-model
   matrix at every step, 9.9 GB.
3. `scripts/haru-gptq.cpp`: H = X^T X per input, rotated per weight as the backend rotates it, GPTQ with one scale
   per output row, damping 10% of the mean diagonal and clip 0.7 (tuned on layer 5 against three held-out
   sessions: FFN gate 9.0% rounded, 4.6% at damping 1% / clip 0.93, 3.7% tuned). It writes the backend's `.w4`
   format (`RKNPU_W4_CODES`). All 208 matrices: mean output error 9.4% rounded, 2.5% GPTQ (in sample; logs in
   `scripts/gptq-layers*.log`). About 6.5 h on 4 threads; the 9216-wide FFN-down matrices take most of it.
4. On the board the codes are in `~/haru/w4-gptq` (1.7 GB); 200 of them load for the NPU-placed matrices, each
   passing the backend's weight check (lowest correlation 0.969).

Working data (captures, model copy, codes) is in `/workspace/.git/haru-work` on the workstation, outside the
repository's tracked files. The workstation must not run more than 4 threads (it overheated at 12).

Open points: calibration is small (4,190 frames, fewer than the width of the 4096- and 9216-wide inputs); layers
0-3 gate/up still run on the CPU in this test; the audio head and codec were not quantized further.

## Step 2 of the real-time path: 4-bit weights with 8- and 12-bit activations on the NPU (2026-12-22) - working

The backend has two new pipelines, `W4A8_HADAMARD` and `W4A12_HADAMARD` (`scripts/patch_digits.py`, also in
`patches/ggml-rknpu2-haru.patch`). The RK3588 NPU only multiplies int4 by int4. Each activation row is therefore
quantized to 8 or 12 bits and sent as 2 or 3 rows of base-16 digits in [-8, 7] to one int4 x int4 product; the int16
results are recombined as sum of 16^d x row d. The product's time does not depend on the number of rows.

| Configuration | Model stage | Step | KLD | Hidden cosine | Latent error | Text-vs-audio WER |
|---|---|---|---|---|---|---|
| 8-bit NPU (`npu2.env`: LM + head + codec MLPs) | 217 ms | 374 ms | 0.005 | 0.984 | 0.32 | 16.5% |
| 4-bit LM, layers 0-3 gate/up on CPU, head on CPU | 183 ms | 433 ms | 0.013 | 0.963 | 0.25 | |
| **4-bit LM whole + head 8-bit on NPU (`w4full.env`)** | **161 ms** | 410 ms | 0.014 | 0.947 | 0.37 | **14.4%** |
| the same plus codec MLPs fp16 on NPU (`w4all.env`) | 164 ms | **319 ms (0.41x)** | not measured | | | not measured |

`w4full.env`: every text-model matrix on `W4A8_HADAMARD` with the GPTQ codes (`RKNPU_W4_CODES`), except the gate/up
matrices of layers 0-3 on `W4A12_HADAMARD` (they break with 8-bit activations and hold with 12), and the audio head
on `W8A8_HADAMARD`. The WER is 12 runs (`scripts/e2e2-results-w4full.tsv`); nobody has listened to the audio.

Where the model stage's 161 ms goes (`RKNPU_PROFILE`, `GGML_OP_PROF`): NPU products of the text model about 89 ms
(0.43 ms each, of which 0.37 ms inside the NPU call: 1.8 GB at about 24 GB/s; the 8-bit pipeline took 134 ms), head
13 ms, and on the CPU logits 34 ms, attention 17 ms, DeltaNet 9 ms.

The digit path is the generic one: activation preparation is scalar and single-threaded for one row (about 6 ms a
step more than the 8-bit path), and the fused W4A4 fast paths are off for it.

## Step 3 of the real-time path: fewer bytes outside the text model (2026-12-22)

| Change | Effect | Accuracy |
|---|---|---|
| `HARU_VOCAB=ascii` (`scripts/patch_vocab.py`): logits over the 127,819 tokens whose text is ASCII, of 248,320 | model stage 164 to 147 ms | On the English test the reference run puts 0.00000 probability outside them |
| `HARU_VOCAB=latin` (140,026 tokens), `words` (112,701) | the same within 2 ms | not evaluated |
| Codec MLPs on `W8A8_HADAMARD` instead of fp16 (`w4all-c8.env`) | encode 78 to 68 ms, decode 81 to 69 ms | teacher-forced numbers unchanged (hidden cosine 0.946, latent error 0.38); text-vs-audio WER 23.2% over 12 runs, where the fp16 codec on the CPU gave 14.4%: short replies ("Hello, hello,") were transcribed wrongly, long ones matched. Not settled by 12 runs. |

Full step with both: **282 ms, 0.47x** (`w4all-c8.env`); with the fp16 codec 306 ms (`w4all.env`).

Per step, `w4all-c8.env` (`RKNPU_PROFILE`, `GGML_OP_PROF`):

| Where | Time | Parts |
|---|---|---|
| Inside NPU calls | 127 ms | text model 74, head 12, codec MLPs 40 |
| CPU work around the NPU calls (rotation, quantization, de-quantization) | 37 ms | text model 15, codec 21 |
| CPU operations | 112 ms | activations 18, unnamed products 18, logits 17, codec depthwise convolutions 10, codec down-sampling 13, DeltaNet 9, concatenations 6, norms 5, the rest 16 |

The NPU alone is busy 127 ms of each 133 ms frame, and it does one thing at a time. Overlapping CPU work with it
(step 4) can therefore approach, but not pass, about one frame per frame: the text model's chain of NPU products and
the CPU work between them is about 136 ms by itself, and the codec's 40 ms of NPU time has to fit into the gaps of
that chain. The forecast made here for step 4 was 180-210 ms a step (0.65-0.75x); it measured 211 ms. Reaching 1.0x would also need the text
model's chain cut by about a fifth (fewer, fused NPU calls for matrices that share an input; vectorized activation
preparation; logits computed while the head runs).

## Step 4 of the real-time path: the 1.0x attempt (2026-12-22) - 0.63x

All numbers are per 133 ms frame, `haru-timing` on cores 4-7, clocks on `ondemand`.

### What was tried

| Change | Result | Kept |
|---|---|---|
| Logits beside the head: the graph split after the hidden state, logits on a second CPU backend while the head runs on the NPU | no gain: both are bound by the same memory bandwidth | no (reverted) |
| `HARU_VOCAB=corpus:<file>` (`patch_vocab_corpus.py`, `patch_vocab_card.py`): logits over the tokens of a word list, every ASCII token of three characters or fewer, the special tokens and the tokens of the character card; 60,743 of 248,320 tokens | model stage 147 to 136 ms | yes |
| Digit pipelines' activation preparation on ggml's OpenMP team (`patch_digits_team.py`) | model stage 136 to 129 ms; output bit-identical | yes |
| The codec on its own threads (`patch_pipeline.py`, `HARU_PIPELINE=1`) | step 284 to 233 ms (fp16 codec), 222 ms (8-bit codec, 2 codec threads), **211 ms** (8-bit codec, 1 codec thread) | yes |
| Codec threads pinned to the little cores, or split between little and big (`patch_pipeline_affinity.py`, `HARU_CODEC_CORES`), 4 codec threads, passive OpenMP wait | 211-232 ms; little cores only about 296-302 ms | no (default left off) |
| Codec MLPs on the CPU in Q8_0 instead of the NPU (`patch_q8_names.py`, `SPEECH_Q8_NAMES`) | encode 125 to 110 ms on four cores: ggml's Q8_0 kernel is slow for the codec's shape (small matrices, thousands of columns) | no (off) |

The word list is hermitdave's FrequencyWords `en_50k` (subtitles). A first list built from Wikitext lacked "Hello",
"Yeah" and "snack" and lost 57% of the probability on one frame; with the subtitle list the reference run puts at
most 0.05% outside the kept tokens. The list is English: another language needs its own corpus file.

### How the pipeline works

Without it a step encodes the user's frame, runs the text model and head, and decodes the model's frame, one after
another. With `HARU_PIPELINE=1`:

- the decode of frame t runs on a decoder thread while step t+1 computes, and step t+1 returns frame t's audio.
  **The audio therefore comes one frame (133 ms) later**, and the first step returns a frame of silence;
- the encode of frame t+1 runs on an encoder thread while step t computes, when the caller has given that frame
  ahead with `Dialogue::set_next()` (a file, or a conversation that has fallen behind, which at 0.63x is always).

Each thread has its own CPU backend, allocator, scheduler and NPU backend (`rknpu_backend()` and the scheduler map
are `thread_local`); the weights and the codec's states are shared.

### Audio check of the pipelined configuration (`w4pipe.env`)

Text-vs-audio WER 20.2% over 12 runs, 99 words (`scripts/e2e2-results-w4pipe.tsv`). The pattern is that of the
sequential 8-bit codec run (23.2%): the long replies are transcribed almost word for word (0-2 errors in 13-21
words, mostly the name "Haru"), and the short "Hello, hello," of seed 1 is transcribed as "Red." in all four
questions. The threads therefore do not damage the audio; the short-reply defect is older than the pipeline and is
not explained yet (8-bit codec, 4-bit text model, or the ASR model on a one-second clip; the 4-bit run with the
fp16 codec on the CPU gave 14.4%). 12 runs do not separate 14%, 20% and 23%.

### Why it stops at 0.63x

(As understood on 2026-12-22. Step 5 corrects it: the first two points are not the cause, the third is.)

Every resource is at or over its budget at the same time.

- **The NPU does one thing at a time.** Text model and head use 86 ms of NPU run time a frame and the codec MLPs 40
  ms: 126 of 133 ms before any waiting. The codec's weights and the text model's sit in different IOMMU domains, and
  jobs from different domains serialize, with a cost at each switch. With the codec's CPU work moved off the text
  model's cores entirely, the model stage still rose from 129 ms to about 185 ms.
- **The big cores are full.** The text model's CPU work between NPU calls wants four cores; the codec's CPU work
  (convolutions, down-sampling, activation preparation) is another 60-70 ms. The little cores are too slow to take it.
- **Memory bandwidth is shared.** NPU and CPU together move about 36 GB/s; each alone 29 and 21.5.

So overlap bought 73 ms where the codec's 140 ms were hoped for.

### What is left

- **Plan item 4** (shared-sign activation reuse, fewer NPU calls): about 10-15 ms, so roughly 200 ms (0.67x).
- **A hand-written int8 dot-product kernel for the codec MLPs on the CPU**, which would leave the NPU to the text
  model alone. The CPU test above shows ggml's kernel does not do it; a kernel written for the codec's shape might
  bring each side to 20-25 ms (an estimate, nothing built). With it the step would be about 170-180 ms (0.75x). It
  competes for the same four big cores, so the gain is uncertain.
- Neither reaches 133 ms. Real time on this board would need a smaller model: about 60% of today's text-model
  bytes per frame, which no 4-bit format on this NPU gives.

## Step 5: what the limit is (2026-12-23) - memory bandwidth

### Profiles that were missing

`RKNPU_PROFILE=1` now prints a table by weight name: calls, and the time before, inside and after the NPU call
(`patch_prof_names.py`, `_stages`, `_after`, `_domain`, `_threads`; `RKNPU_PROFILE_AFTER=4` leaves out the warm-up,
`RKNPU_PROFILE_SHAPES=1` adds the shapes). `GGML_OP_PROF=2` adds shapes to the CPU profile (`patch_prof_shapes.py`).

Sequential `w4all-c8.env`, per step:

| Part | Before the call | NPU call | After |
|---|---|---|---|
| Text model, 208 products | 17.7 ms | 68.5 ms | 0 |
| Head, 17 products | 0.4 ms | 12.1 ms | 0 |
| Codec decoder, 52 products | 8.6 ms | 19.9 ms | 3.8 ms |
| Codec encoder, 50 products | 7.7 ms | 18.8 ms | 3.5 ms |

The text model's 68.5 ms is its 1.9 GB of 4-bit weights at 29 GB/s: bound by memory, not by the NPU's arithmetic.
Half of the codec's NPU time is its bottleneck stage (2048x8192 matrices on one row, 268 MB a side per frame); the
rest is small matrices on 40 to 3,200 rows, where the job is all hand-over.

### What was changed

| Change | Sequential | Pipelined | Result |
|---|---|---|---|
| Digit activation preparation on the calling thread with NEON, the rotation computed once for a matrix with two K segments (`patch_digits_serial.py`, default on, `RKNPU_DIGIT_SERIAL=0` for the team) | 131 to 131 ms model stage: the time moves into the NPU call | 212 to 200 ms | kept; teacher-forced numbers identical to the digit |
| `OMP_WAIT_POLICY=active` / `passive`, `GOMP_SPINCOUNT` | 137-144 ms model stage | not better | not used |
| `RKNPU_DISPATCH_POOL=1` (NPU calls from pool threads) | 122 ms model stage, codec +4 ms a side | 199 ms | not used |
| `RKNPU_NAME_DOMAINS=head.=1` (`patch_name_domains.py`): the head in the second IOMMU domain, so that the encoder's weights share the text model's | no change | 202-205 ms against 213 ms with the codec forced into the other domain | available, not in the configuration: the effect is within the run-to-run spread |
| Codec stages with 200 rows or more on the CPU in fp16 (`w4pipe-big3.env`) | - | model stage 168 ms, but the codec threads need 195 ms a frame | superseded by the next line |
| `RKNPU_CPU_NAMES` (`patch_cpu_w8a8.py`): W8A8 products of the named weights on the CPU with SDOT, with the NPU path's own arithmetic (same rotated int8 weights, same rounding, exact int32 sums, same de-quantization) | 268 to 255 ms | 197-201 ms with all of the codec on the CPU, the same as with it on the NPU | kept as an option (`w4final.env`); bit-identical |
| Core placement: text model pinned to 2 or 3 big cores, codec threads on the others or on the little cores (`SPEECH_THREADS`, `HARU_CODEC_CORES`) | - | 186-202 ms | not used: the best case (186 ms) depends on which cores the scheduler gives the codec |

### The experiment that explains it

With the codec entirely on the CPU and its threads on the little cores, the text model has the NPU and the four
big cores to itself, and its stage still takes 189 ms against 130 ms alone. What is left to share is memory.
Tested directly, sequential configuration, model stage:

| Beside the conversation | Model stage |
|---|---|
| nothing | 128 ms |
| a loop that only computes, on a little core | 130-132 ms |
| one `dd if=/dev/zero of=/dev/null bs=64M` (a memory copy) on a little core | 158 ms |
| two of them | 184 ms |

One memory stream on a slow core costs the text model 23%. The NPU's weight reads already fill the memory bus, and
every byte another thread moves is taken from them. That is why overlapping the codec with the text model gains
little whichever device or core runs the codec, and why the step of the pipelined configurations is the same
200 ms in every arrangement: it is the frame's bytes divided by the bus.

Per frame the board moves about 1.9 GB of text-model weights, 0.36 GB for the head, 0.54 GB for the codec's
bottleneck stage, about 0.16 GB for the logits, and the tensors of the DeltaNet state and the codec's CPU operations
(not measured; several hundred MB).

### Larger audio check (item 5)

Four questions, seeds 4 to 9, text against the transcript of the audio (`scripts/e2e2-results-big.tsv`):

| Configuration | Runs | Words | WER | Runs with at most 1 error | Runs with every word wrong |
|---|---|---|---|---|---|
| `w4pipe` (8-bit codec MLPs, codec threads) | 24 | 215 | 28.4% | 10 | 4 |
| `w4full` (fp16 codec on the CPU, sequential) | 24 | 207 | 23.7% | 15 | 4 |

The first 12 runs (seeds 1-3) gave 20.2% and 14.4%, so the fp16 codec is ahead by about 5 points in both sets:
the 8-bit codec MLPs cost some intelligibility. Neither is clean. Both have replies that come out as other words
entirely, mostly short ones and the name "Haru"; how much of that is the 4-bit text model, the codec, or the ASR
model on one-second clips is not separated. Nobody has listened to the files
(`~/haru/tests/e2e/*-s[4-9].wav`).

### What could still be gained, and what cannot

Each of these removes bytes; none is started.

- Codec bottleneck stage at 4 bits (needs captures of the codec's activations and a GPTQ run for 32 matrices):
  -0.27 GB a frame.
- Head at 4 bits (GPTQ; the head is the part most sensitive to error): -0.18 GB.
- A smaller logits vocabulary (30k): -0.08 GB. The DeltaNet state updated in place instead of copied: about -0.1 GB.

Together about 0.6 GB of roughly 4 GB: an estimated 165-175 ms a step (0.8x), for a week or more of work and new
quality risks. Real time needs about a third fewer bytes, which means a smaller text model: at 4 bits its weights
alone take 66 ms of the 133 ms on an idle bus, and the bus is not idle.

### Fewer text-model bytes (ideas, 2026-12-24; nothing started)

The text model's 1.9 GB is nearly half of the frame's bytes, and real time needs it cut by roughly 35-40% (its chain
alone is about 130 ms with no codec running). The bit width is at the floor: the NPU's smallest format is 4-bit, so
3-bit or 2-bit weights would still be read as 4-bit. What is left is removing weights. About 60% of them are the
three feed-forward matrices of each layer (2560x9216, 32 layers).

| Idea | Bytes saved | Risk |
|---|---|---|
| Skip the layers the output depends on least | about 3% a layer; 6-8 layers give 19-25% | published results on text models: 10-25% of layers with moderate loss; here the audio output must stay stable too |
| Narrow the feed-forward blocks: drop the least-used hidden units, re-fit `ffn_down` on the captured activations | 30% of the units give about 18% | noticeable loss without fine-tuning |
| Low-rank factors (activation-aware SVD) | perhaps 15-20% | LLM weights are not very low-rank; stacks badly with 4-bit |
| A Haru on a smaller backbone | 50% or more | only the model's authors can train it; not checked whether one exists |

Without fine-tuning the odds that speech stays intelligible at 35-40% are low; with fine-tuning it is a training
project (GPU, speech data), not a port.

A bounded first step, about two days, if this is taken up again: with the teacher-forcing setup, skip each of the 32
layers in turn and zero the least-used 10/20/30% of feed-forward units, record the drift from the CPU reference,
and combine the cheapest removals until the drift reaches today's 4-bit configuration. That gives bytes saved
against accuracy lost before any speed work.

Decision (user, 2026-12-24): stop here; the work is saved as it stands.

## What is on the board

- `~/haru/speech.cpp`: speech.cpp d3eba60 with the patches applied, built in `build/` (`speech`, `haru-timing`).
- `~/haru/models/Haru-4B-Q8_0.gguf` (6.6 GB); `~/.cache/speech.cpp` holds qwen3-asr-0.6b (0.84 GB) for the audio check.
- `~/haru/*.env`, `run.sh`, `exp.sh`, `e2e.sh`, `e2e2.sh`, `haru_cmp.py`: copies are in `scripts/`.
- `~/haru/tests`: test questions, replies and logs. `tests/ref.bin` is the CPU reference the accuracy check forces on.
- `~/haru/w4-gptq`: the GPTQ 4-bit codes of the text model (208 files, 1.7 GB); `~/haru/vocab/en-words.txt` and its
  `.haru-vocab` cache: the logits vocabulary.
- `~/haru/w4pipe.env`: the fastest configuration (200 ms). Run it with
  `( set -a; . ./w4pipe.env; set +a; ./run.sh out )` (writes `tests/out.wav`). The file's values are quoted, so it must
  be sourced; `env $(cat w4pipe.env)` passes the quotes on and silently runs everything on the CPU.
- `~/haru/w4final.env`: the same with every codec MLP on the CPU int8 kernel (the codec does not use the NPU).
- The board's disk is 93% full (4.5 GB free).
- Removed to make room: the two Ternary-Bonsai-2-27B GGUF files in `~/bonsai2/models` (13 GB).
- `~/rk-llama.cpp-rebase` was only run (Qwen3.5-4B proxy benchmark), not changed.

Before the port, plain Qwen3.5-4B Q8_0 in the existing NPU build gave the per-token estimate: CPU 212 ms, NPU W8A8
174 ms, NPU W4A4 99 ms.

## Conclusion

Haru-4B runs on the RK3588 NPU with intelligible speech at 0.67x real time (200 ms a step): 4-bit GPTQ weights for
the text model, 8-bit head and codec MLPs, a 60k-token logits vocabulary and the codec on its own threads. That is
3 times the stock CPU speed. Live conversation needs 1.0x and is out of reach for this model on this board. The
limit is the memory bus: the NPU's weight reads fill it, and CPU work beside them slows them down in proportion to
the bytes it moves (Step 5). About 0.8x is the most the remaining ideas could give.

The earlier finding that the model "does not survive 4-bit" holds for plain rounding and for the Q4_K file; GPTQ
codes with 8-bit activations (12-bit for the FFN inputs of layers 0-3) do work.

Independently of quantization, the model's answers to the four test questions are weak: on the CPU reference it
gives an answer that fits the question in about 3 of 12 runs and a greeting or nothing in the others
(`scripts/e2e2-results.tsv`). The audio check measures whether the speech says the text, not whether the text is
a good answer.

For live speech on this board the models that fit are Gemma-4 E4B (audio input, NPU) and LFM3-Audio/Omni-2B.

## Not done

- The byte reductions listed at the end of Step 5.
- A listening test by a person, and any language other than English (calibration set and logits vocabulary are
  mostly English).
- The short-reply defect in the audio check ("Hello, hello," transcribed as "Red.") is not explained.
- `HARU_PIPELINE` in a live microphone session: it was measured with `haru-timing` and the file-driven `speech`
  runs only.
- The board's `~/haru/speech.cpp` tree is the source of truth; `patches/` holds its diffs against speech.cpp d3eba60,
  ggml 2e03212 and this repository's `ggml/src/ggml-rknpu2`. The `patch_*.py` scripts are the same changes one by one.
