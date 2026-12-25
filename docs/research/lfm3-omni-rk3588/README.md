# LFM3-Omni-2B on the RK3588 NPU: spoken replies faster than real time

**Result (2026-12-24, after the second speed round).** LFM3-Omni-2B answers a spoken question with speech on the
Orange Pi 5 Ultra (RK3588, 16 GB) at 1.18–1.39× real time over the `/v1/realtime` endpoint of `llama-server`, with the
first audio 0.5–0.9 s after the user stops speaking. The CPU alone reaches 0.78–0.91×. Plain speech synthesis runs at
1.45× (CPU: 0.89×). Before the second round the NPU figures were 1.11–1.23× and 1.29×
(see [Second speed round](#second-speed-round-eleven-experiments)).

**Update (2026-12-25).** Some replies stopped speaking before their text was finished. The cause was found, the
4-bit codes were changed so that it no longer showed in 72 seeded replies, and a guard finishes the speech if it
still happens (see [Replies that stopped speaking early](#replies-that-stopped-speaking-early)). What state
everything is in, on the branch and on the board, and what is still open is in
[Status and handover](#status-and-handover).

| | CPU (Q4_0, 4 × A76) | NPU (`omni-npu.env`) |
|---|---|---|
| Speech synthesis (`llama-tts`), generation only | 0.89× real time | **1.45×** |
| Words wrongly heard back by a recognizer (20 runs, 352 words; CPU 10 runs, 176 words) | 0 | 2 (0.6%) |
| Realtime spoken reply, six single questions (NPU: three runs of the six) | 0.85–0.89× | **1.24–1.39×** |
| Realtime spoken reply, the same six as one conversation (NPU: three runs) | 0.78–0.91× | **1.18–1.33×** |
| Longest wait a player would have for audio (single / conversation) | 6.1 s / 5.0 s | 0.01 s / 0.08 s |
| First audio after the end of speech | 0.66–0.79 s | 0.49–0.91 s |
| Realtime replies whose audio stopped before the text was finished | 0 of 12 | 2 of 48 with the first codes; 0 of 72 with the mixed codes and the guard off; the guard finishes any that remain (see [Replies that stopped speaking early](#replies-that-stopped-speaking-early)) |
| Spoken command → tool call, realtime | 3.0–5.0 s | 1.2–2.7 s |
| Tool calls, 7 commands (spoken / typed) | 7/7, 7/7 | 7/7, 7/7 |
| Speech recognition, 13 recordings, 118 words | 1 word differs ("30%" for "thirty percent") | the same |
| Text KLD against the Q8_0 file on the CPU | 0.170 | 0.222 (0.212 with the first codes) |
| Peak memory (speech only / with images) | 2.8 / 3.4 GB | 3.0 / 4.8 GB |

"Real time" means the audio is produced as fast as it plays: one speech frame is 80 ms, so real time needs
12.5 frames per second. In this document the audio's quality is judged only by a speech recognizer
(qwen3-asr-0.6b) reading it back.

The code is on branch `feat/lfm3-omni-npu` (cut from `feat/lfm3-npu`). The earlier CPU-only tests of this model are
in [`../lfm3-rk3588/README.md`](../lfm3-rk3588/README.md); the Haru-4B work that produced the 8-bit-activation
pipeline is in `docs/research/haru-rk3588/` on branch `research/haru-rk3588`.

## How to run it

On the board, in `~/omni-tests` (the checkout is `~/rk-llama.cpp-omni`):

```
./serve.sh omni-npu          # llama-server on port 8099 with the NPU configuration
~/venv-lfm3/bin/python rt2.py 8099 out q/q1.wav q/q2.wav    # spoken turns over /v1/realtime, with a playback check
kill $(cat server.pid)
```

`omni-npu.env` is the configuration. It must be sourced (`set -a; . ./omni-npu.env; set +a`), which `serve.sh` does:

| Setting | What it does |
|---|---|
| `RKNPU_HYBRID=W4A8_HADAMARD` | Backbone: 4-bit weights, 8-bit activations |
| `RKNPU_W4_CODES=<dir>` | The 4-bit weights come from GPTQ codes made from the Q8_0 file |
| `RKNPU_NAME_PIPELINES="a.gen=W8A8_STANDARD,..."` | The projector file (depthformer, audio decoder, audio and vision encoders) runs 8-bit |
| `RKNPU_LMHEAD_W4=0` | The vocabulary projection runs 8-bit |
| `GGML_CPU_FA_GROUPED_3PASS=1` | Faster CPU attention at decode (see below) |
| `LFM3A_CODEC_FRAMES=2` | The audio decoder runs once per two frames; the audio arrives in pieces of 160 ms |
| `-mmdev RKNPU` (server argument) | Puts the projector file on the NPU |

Files needed on the board: `LFM3-Omni-2B-Q4_0.gguf`, `mmproj-LFM3-Omni-2B-Q8_0.gguf` and the 142 code files in
`~/omni-tests/w4-gptq-mix`. That folder holds links: the codes made from `LFM3-Omni-2B-Q8_0.gguf`
(`~/omni-tests/w4-gptq`, 702 MB) for all weights but the feed-forward weights of layers 8–11, which take the codes
made from the Q4_0 file (`~/omni-tests/w4-gptq-q4`, 702 MB; see
[why](#the-lean-comes-with-the-weights-of-the-q8_0-file-mostly-through-the-feed-forward-weights-of-layers-611)).
The codes are tied to the Q4_0 file by a hash of each tensor. They are not in the repository; `gptq-w4` makes each
set in 30 minutes on the board and `codes-mix.sh` makes the folder (commands in *Reproduce*). The speed and accuracy
tables below were measured with the codes from the Q8_0 file alone; the checks of the mixed codes are in that
section.

## How the model spends a frame

A reply is a sequence of slots. An audio slot produces one 80 ms frame in three steps:

1. **Depthformer**: three passes of a small 3-layer transformer turn the backbone's hidden state into the 12 codes
   of the frame, plus one small pass that builds the embedding fed back to the backbone.
2. **Audio decoder**: an 8-layer transformer turns the codes into sound.
3. **Backbone step**: the 1.7 B-parameter LFM3 model reads the fed-back embedding and gives the next hidden state.

Over `/v1/realtime` the model interleaves: 6 text tokens, then 12 audio frames, until the text is finished; after
that only audio frames. A text slot is one backbone step with the vocabulary projection.

Time per slot (ms), measured with `LFM3A_PROF=1`:

| | CPU | NPU, first try (4-bit backbone only) | NPU, first round | NPU, second round |
|---|---|---|---|---|
| Depthformer | 37 | 40 | 17.8 | 13.5 |
| Audio decoder | 6.1 | 6.0 | 5.9 | 3.7 |
| Backbone step, audio slot | 45 | 43.5 | 35.7 | 36 |
| **Audio frame** | **88** | **90** | **59** | **53** |
| Backbone step, text slot | – | – | 43 | 40 |

The text slot's 40 ms is from plain text generation (25.3 tokens/s, `textgen.py`); the 43 of the first round was
measured inside a spoken reply.

What the NPU's backbone step is made of: 29 ms inside the NPU, which is the time to read the 0.85 GB of 4-bit
weights once at the memory bus's ~29 GB/s. The remaining 7 ms is activation preparation and the CPU's operations
(norms, short convolutions, attention). The 8-bit path reads twice the bytes and takes 61 ms, which is why it cannot
reach real time (0.86×).

## What was changed

| Change | Effect | Where |
|---|---|---|
| Depthformer and audio decoder on the NPU (`-mmdev RKNPU`) | Depthformer 37 → 17.8 ms per frame | no code change |
| W4A8 / W4A12 pipelines (4-bit weights, activations sent as two or three base-16 digit rows) ported from the Haru-4B work, with `RKNPU_NAME_PIPELINES`, the by-name profile and the other switches of that patch | Text KLD 0.75 → 0.61 at the same speed as W4A4 | `ggml/src/ggml-rknpu2/` |
| GPTQ codes for the Omni backbone, from the Q8_0 weights | Text KLD 0.61 → 0.21; tool calls 6/7 → 7/7 | `RKNPU_W4_CODES`, tool `docs/backend/rknpu2-w4a4-sim/gptq-w4.cpp` |
| The vocabulary projection is skipped on audio frames whose next slot is also audio: `llama_set_embeddings_only()` | Backbone step 39.9 → 36.7 ms; audio bit-identical | `src/llama-graph.cpp`, `tools/mtmd/mtmd-helper-gen.cpp` |
| Three-pass CPU attention kernel for decode, opt-in | 19.25 → 19.97 t/s at a 4096-token context | `ggml/src/ggml-cpu/ops.cpp` |
| Depthformer output scores only for the codebooks sampled in the pass (codes marked `-2`); input projection computed by the first pass of a frame and reused by the others | Depthformer 17.8 → 13.5 ms; audio bit-identical | `tools/mtmd/models/lfm3a-gen.cpp`, `mtmd-graph.cpp`, `mtmd-subcontext.cpp`, `mtmd-helper-gen.cpp` |
| Audio decoder on `LFM3A_CODEC_FRAMES` frames per call (a block of frames that ends is decoded at once) | 5.9 → 3.7 ms per frame with 2 | `tools/mtmd/mtmd-helper-gen.cpp` |
| `LFM3A_SCHEDULE` (codebooks revealed per depthformer pass), off by default | 13.5 → 10.0 ms with `6,6` | `tools/mtmd/mtmd-helper-gen.cpp` |
| Profiles: `LFM3A_PROF=1` (stages per slot and per 500 positions), `MTMD_ENC_PROF=1` (build, inputs, compute per projector call), `GGML_FA_PROF=1` (attention passes), `GGML_CPU_OP_PROF=1` (CPU time per operation and shape) | measurement only | `tools/mtmd/`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cpu/ggml-cpu.c` |

`LFM3A_SKIP_HEAD=0` turns the projection skip off. All switches are read from the environment; without them the build
behaves as `feat/lfm3-npu` does, except for the two depthformer changes of the second round, which are on by default
and leave the output bit-identical (`LFM3A_HEAD_PICKED=0`, `LFM3A_PROJ_ONCE=0` turn them off).

## Second speed round: eleven experiments

Each experiment was measured with `scripts/bench.sh` (one fixed sentence, 96 frames, stage times from `LFM3A_PROF=1`,
and the MD5 of the audio to see whether it changed). Baseline of the round: depthformer 18.2 ms, audio decoder 6.0 ms,
backbone step 36.8 ms.

| # | Experiment | Result | Kept |
|---|---|---|---|
| 1 | Clock frequencies under load; 3 threads; little cores added; pinned threads | CPU, NPU and memory clocks already at their maximum. 3 threads: 1.13× instead of 1.20×; cores 3–7: 0.97×; `OMP_PROC_BIND`: no change | no |
| 2 | Per-operation CPU profile (`GGML_CPU_OP_PROF=1`) | Found that the depthformer's output scores (12 codebooks × 2017 codes × 1024, on the CPU) cost 1.33 ms per pass, 4 ms per frame | tool |
| 3 | Depthformer output scores only for the codebooks sampled in the pass (4 of 12) | Depthformer 17.7 → 15.0 ms; audio bit-identical | **yes** |
| 4 | Depthformer input projection once per frame instead of in each of the three passes | Depthformer 15.3 → 13.4 ms; audio bit-identical | **yes** |
| 5 | Audio decoder on several frames per call (`LFM3A_CODEC_FRAMES`) | Per frame: 5.9 ms (1), 3.7 ms (2), 3.1 ms (3), 2.7 ms (4). With 2 or 3 the audio differs from the per-frame audio by 54 dB below the signal (largest sample difference 85 of 32768); with 4 or more by 27 dB, so 2 is used | **yes**, 2 |
| 6 | Fewer NPU cores | Backbone step 36.8 ms (3 cores), 45.5 ms (2), 76.6 ms (1) | no |
| 7 | 4-bit vocabulary projection (`RKNPU_LMHEAD_W4=1`, and forced by name) | No change in speed or output: the projection of this file is already 4-bit | no |
| 8 | Depthformer with 4-bit weights (`a.gen.code=W4A8_HADAMARD`) | 13.7 ms against 13.5 ms and other samples: its products are not limited by reading the weights | no |
| 9 | Two depthformer passes per frame instead of three (`LFM3A_SCHEDULE=6,6`), or one (`12`) | Depthformer 13.5 → 10.0 ms (two), 6.7 ms (one). Not what the model was trained with; other samples | option (`omni-npu-p2.env`) |
| 10 | A share of each backbone product on the CPU while the NPU computes the rest (a NEON kernel on the same packed 4-bit weights, on the team thread that has no NPU core) | Audio bit-identical, no gain at 4–13% of the columns (37.1 ms), slower at 20% (41.5 ms). The kernel reaches 6–7 GB/s alone, but with the NPU running every byte the CPU reads slows the NPU by as much. Code removed | no |
| 11 | Software prefetch of the key/value rows in the CPU attention kernel | 2048-token context: 23.25 → 22.8 tokens/s. Code removed | no |

**What the profiles say about the rest.** A frame is now about 53 ms. About 41 ms of it is inside NPU calls, and the
backbone's part (30 ms) is bound by memory speed: its time per product is 37 µs plus the weight bytes at 29.6 GB/s
(142 products per step). A sampling profile (`perf`) of the generation phase shows 65% of the four threads' time
waiting for the NPU; no single CPU function is above 5%.

A probe with a plain memory-reading loop on the little cores gave 12.9 GB/s beside the running NPU, which suggested
spare memory speed; experiment 10 showed that it is not available to a kernel that reads the weights.

**Result of the round** (`ttseval.sh`, `rteval.sh`; the realtime rows of the last two columns are 6 + 6 replies,
the "kept" column 18 + 18):

| | Before | Experiments 3 and 4 | + two-frame decoder (kept, `omni-npu.env`) | + two passes (`omni-npu-p2.env`) |
|---|---|---|---|---|
| Speech synthesis, 20 runs | 1.29× | 1.40× | **1.45×** | 1.54× |
| Word errors in those 20 runs (352 words) | 2 | 2 | 2 | 2 |
| Realtime, single questions | 1.14–1.22× | 1.11–1.33× | **1.24–1.39×** | 1.31–1.49× |
| Realtime, conversation turns 1–2 | 1.19–1.23× | 1.26–1.27× | **1.28–1.33×** | 1.34–1.42× |
| Realtime, conversation turns 3–6 | 1.11–1.15× | 1.16–1.22× | **1.18–1.27×** | 1.26–1.31× |
| Worst lag, single / conversation | 63 / 413 ms | 7 / 246 ms | **14 / 79 ms** | 13 / 4 ms |
| First audio after the end of speech | 0.45–0.71 s | 0.44–0.86 s | 0.49–0.91 s | 0.48–0.75 s |

The word errors of the first three columns are "turned" heard as "turn" in both seeds; with two passes they are
that word once and "30%" written for "thirty percent" once. The 1.11× in the second column is a reply whose audio
stopped early (see Limits), so most of its time was the slower text phase.

**The kept changes do not change what is generated.** All 20 files of the speech check are byte-identical to the files
made before the round (with the per-frame decoder). With a fixed server seed (`--seed 7`) a three-turn realtime
conversation is reproducible, and its audio is byte-identical with experiments 3 and 4 switched off
(`LFM3A_HEAD_PICKED=0 LFM3A_PROJ_ONCE=0`): 1.16–1.20× without them, 1.25–1.29× with them. Text KLD is unchanged
(0.212384).

## Accuracy

**Text (backbone).** KLD against the Q8_0 file on the CPU, wikitext-2 test, 8 chunks of 512 (`kld.sh`):

| Configuration | KLD | Same top token |
|---|---|---|
| Q8_0 file, NPU 8-bit | 0.031 | 91.6% |
| Q4_0 file, CPU | 0.170 | 80.9% |
| **Final: 4-bit GPTQ weights, 8-bit activations** | **0.212** | **77.6%** |
| 4-bit weights rounded from the Q8_0 file, 8-bit activations | 0.370 | 70.0% |
| 4-bit weights rounded from the Q4_0 file, 8-bit activations | 0.607 | 64.8% |
| 4-bit weights and 4-bit activations (the backend's default for a Q4_0 file) | 0.748 | 61.7% |

12-bit activations on the first four layers or on all layers gave 0.212 and 0.211: no gain, not used.

**Speech.** Ten sentences are spoken and transcribed back (`ttseval.sh`); numbers and spelling are normalized on
both sides.

| Configuration | Runs | Word errors | Speed |
|---|---|---|---|
| CPU | 10 | 0 / 176 | 0.89× |
| 4-bit weights and activations | 10 | 2 / 176 | 1.14× |
| 8-bit backbone | 10 | 0 / 176 | 0.86× |
| 4-bit weights (rounded), 8-bit activations | 10 | 0 / 176 | 1.21× |
| **Final** | 20 | 2 / 352 | **1.29×** |

The two errors of the final configuration are the same word in both seeds: "turned" heard as "turn". The first three
rows were measured before the projection skip, so their speeds are about 4% lower than they would be now.

**Agent tests** (the set of `../lfm3-rk3588`, `agent.sh`): tool calls 7/7 spoken and 7/7 typed, as on the CPU. With
weights rounded from the Q4_0 file it was 6/7: the question "how many minutes are there in two hours?" was answered
with a `set_timer` call. All four image questions were answered correctly.

**Speech recognition** (`asr.py`, system prompt "Perform ASR in English." as the model card says): the 7 spoken
commands and the 6 spoken questions are transcribed exactly on the CPU and on the NPU, except that both write "30%"
for "thirty percent" (`results/asr.txt`).

The agent set's own transcription test uses the user prompt "Transcribe the audio." and is not a valid measure: with
it the CPU transcribes 4 of 7 recordings (it answers two questions and cuts one sentence short) and the final
configuration 2 of 7 (four cut short). The recognition check above replaces it.

**Realtime replies** (`rteval.sh`, scored by `rtscore.py`): the recognizer's transcript of each spoken reply is
compared with the reply's text, word by word (`results/speed2-realtime-scores.txt`).

| Configuration | Replies | Replies with a difference | Words that differ |
|---|---|---|---|
| CPU | 12 | 0 | 0 / 391 |
| NPU before the second round | 12 | 1 | 1 / 410 |
| NPU, experiments 3 and 4 | 12 | 4, one of them audio that stopped early | 31 / 430 |
| NPU, kept configuration, three runs | 36 | 7, one of them audio that stopped early | 17 / 1328 |
| NPU, two passes | 12 | 2 | 2 / 447 |

Apart from the two replies that stopped early, the differences are single words: a repeated word ("fashion,
fashion"), a dropped article, "sunsets" for "sunset". An earlier version of this document said that all 12 replies
of the first round matched; that was checked by eye on texts cut at 300 characters, and the scorer finds one word.

## Realtime test

`rt2.py` streams each spoken question at microphone pace, collects the reply, and checks every audio chunk against
the moment a player that started at the first chunk would need it. "Worst lag" is the longest the player would wait.

| Six questions | NPU speed | NPU worst lag | CPU speed | CPU worst lag |
|---|---|---|---|---|
| One session each | 1.24–1.39× | 0–14 ms | 0.85–0.89× | 0.9–6.1 s |
| One conversation, turns 1–2 | 1.28–1.33× | 0–10 ms | 0.80–0.91× | 0.9–3.9 s |
| One conversation, turns 3–6 | 1.18–1.27× | 0–79 ms | 0.78–0.84× | 2.4–5.0 s |

The NPU columns are three runs of the kept configuration. The two paragraphs below describe the first round
(1.11–1.23×, worst lag up to 413 ms); the causes are the same, the margins are now wider.

**Why there is any lag on the NPU.** While the text is still being written, six text slots (6 × 43 ms) come between
every twelve audio frames, so one second of audio (0.96 s) costs about 0.97 s at the start of a session and about
1.07 s at 1500 tokens of context. The reply falls behind slightly in that phase and catches up once the text is
finished. A player that buffers 0.5 s before starting hides it in every case measured here.

**Why a long conversation is slower.** Each step reads the whole key/value cache of the six global attention layers:
about 12 MB per 1000 tokens of context. That costs about 3 ms per step per 1000 tokens (backbone step 36 ms at the
start, 42 ms at 1500+). The time is the memory read itself: the new kernel removed the arithmetic overhead and gained
only 4%. The six-turn conversation ends near 2000 tokens (about two minutes of talk).

## Tried and not used

| Idea | Result |
|---|---|
| Audio decoder on a background thread beside the backbone step | Audio identical, but 1.22× → 1.07×: two thread teams compete for the four big cores |
| `OMP_WAIT_POLICY=passive` or a short spin count | 1.22× → 0.96–0.99×: the threads wake too slowly between the many small NPU calls |
| Depthformer or audio decoder products on the CPU's int8 path (`RKNPU_CPU_NAMES`) | Depthformer 17.8 → 58 ms, decoder 5.9 → 9.7 ms |
| 12-bit activations | No KLD gain |
| 8-bit backbone | 0.86×: twice the weight bytes per step |

## Checks of the existing models

The LFM3 and Gemma-4 guard suites were run against this build:

| Suite | Result |
|---|---|
| Gemma-4 E4B (`docs/backend/rknpu2-autoresearch/cpu-npu-2/guard.sh`, `PPL_BASE=27.6076`) | pass: PPL32 27.6076 (unchanged), KLD 0.6047, same top token 69.8%, census pass, flash attention 34/34, RoPE 7/7, GLU 12/12, FFN 4/4, server decode-identical 4/4 in 3 runs |
| LFM3-1.7B (`docs/backend/rknpu2-lfm3/guard-lfm3.sh`) | pass: three censuses pass, KLD 0.030847 and same top token 91.863% (both unchanged), flash attention 34/34, RoPE 7/7, GLU 12/12, FFN 4/4, long server prompt pass, tool calls 7/7, 6/7, 6/7 |

Both were run with `RK_DIR='~/rk-llama.cpp-omni' RKNPU_BOARD=rk3588`. The LFM3 suite needs `llama-mtmd-cli` built
in the checkout.

## Replies that stopped speaking early

In the second speed round 2 of 48 realtime replies ended their audio after the first clause while the text was
complete. A third one was caught with a fixed seed (`--seed 3`, question 4), which makes it replayable.

**What happens.** A spoken reply is written in blocks: six text tokens, twelve audio frames, and so on. When the
text is finished the model writes `<|text_end|>` and speaks the rest; the audio is several seconds behind the text
at that point. In the failing replies the model wrote `<|im_end|>` (end of turn) in that slot instead. The reference
implementation ends the turn there, and so does this one, so the speech still owed was never generated: 9.6 s of
audio for a 50-word text that needs 21.5 s. No end-of-audio code was involved: `LFM3A_EOS_LOG=1` shows a stray
end code has a chance of about 1e-7 per frame during speech, and a real ending has all four codebooks of the first
pass at 1.0.

**Why.** The same tokens and audio frames were replayed through other backbone configurations
(`LFM3A_TRACE_OUT` / `LFM3A_TRACE_IN`), reading the probabilities at the slot where the turn ended:

| Backbone | `<\|text_end\|>` | `<\|im_end\|>` |
|---|---|---|
| Q8_0 on the CPU | 0.887 | 0.100 |
| Q4_0 on the CPU | 0.990 | 0.007 |
| NPU, 8-bit weights and activations | 0.950 | 0.034 |
| NPU, 4-bit weights by plain rounding, 8-bit activations | 0.683 | 0.060 |
| NPU, 4-bit GPTQ weights, 8-bit activations (the kept configuration) | 0.430 | **0.560** |

Text tokens are picked greedily, so 0.56 against 0.43 ends the turn. Over 12 replies that ended normally (seeds 1
and 2, six questions), the probability of `<|im_end|>` in that slot was on average 0.2% on the Q8_0 CPU backbone
(highest 1.5%), 1.7% with the GPTQ codes (highest 12.6%) and 1.6% with plain 4-bit rounding (highest 16.3%). So the
model itself leaves the choice slightly open, and the NPU backbones leaned further toward `<|im_end|>` in these
replies. A larger comparison (next section) shows that neither the 4-bit weights nor the calibration data can be
singled out for it. Three early endings in about 100 replies fit these numbers. The layer search further down
then found what these backbones share: their weights were made from the Q8_0 file
(see [the section](#the-lean-comes-with-the-weights-of-the-q8_0-file-mostly-through-the-feed-forward-weights-of-layers-611)).

**What is done.** `LFM3A_FINISH_SPEECH=1` takes an `<|im_end|>` inside a speech block, before `<|text_end|>`, as
`<|text_end|>`: the text ends and the speech of the written text is finished. It is off by default (the reference
behaviour) and set in `omni-npu.env`, `omni-npu-p2.env` and `omni-npu-c1.env`. Since 2026-12-25 these
configurations also use mixed GPTQ codes that make the wrong token rare in the first place (last section of this
chapter); the checks in the next paragraph were made before that, with the first codes.

**Checked with the guard on.** The failing reply (`--seed 3`, question 4) now has 21.5 s of audio, its transcript
equals the 50-word text and it ends with an end-of-audio frame. Seeds 3, 5 and 6 (36 replies): every reply ends
with an end-of-audio frame after `<|text_end|>`. A full `rteval.sh omni-npu`: 12 replies, none cut off, 1 of 441
words heard differently, 1.24–1.35× single and 1.21–1.29× in the conversation. `agent.sh omni-npu`: tool calls
7/7 spoken, 7/7 typed, 6 of 6 realtime commands called their tool. Files: `results/early-end-*.txt`.

**Not done.** The guard was not run on the CPU configurations. A reply whose text itself is cut short by an early
`<|im_end|>` in the middle of a sentence would be spoken as written; that was not seen (the highest probability of
`<|im_end|>` away from the end of the text was 0.26 in the failing reply, below the word that was chosen).


### GPTQ codes calibrated on spoken conversations: no gain

The codes in use were calibrated on wikitext only, so new codes calibrated on speech were the obvious cure to try.
48 new spoken questions (`calib-questions.txt`, not the test questions) were answered by the Q8_0 backbone on the
CPU, alone and in four conversations of six (72 replies, 788 s of speech), and every decoder input was recorded
(`LLAMA_DUMP_DECODE_INPUTS`, `calib-record.sh`): 16,960 positions, 12,599 of them audio frames. `gptq-w4
--calib-inputs` added them to the 64 wikitext chunks (45 minutes on the board).

To compare, 24 replies to the test questions were recorded on the Q8_0 CPU backbone (the teacher, seeds 1–4) and
replayed on each configuration (`replay.sh`, `evalstat.py`; 998 text slots):

| Backbone | First choice differs from the teacher | −log p of the teacher's tokens | `<\|im_end\|>` at the end of the text, mean / highest |
|---|---|---|---|
| Q8_0 on the CPU (teacher) | 0% | 0.189 | 0.003 / 0.04 |
| Q4_0 on the CPU | 7.8% | 0.290 | 0.0002 / 0.002 |
| NPU, 8-bit weights, 8-bit activations | 3.3% | 0.217 | 0.009 / 0.14 |
| NPU, 4-bit GPTQ codes from wikitext (in use) | 15.3% | 0.442 | 0.007 / 0.10 |
| The same with 12-bit activations | 15.0% | 0.437 | 0.005 / 0.07 |
| NPU, 4-bit GPTQ codes from wikitext and speech (new) | 15.8% | 0.455 | 0.008 / 0.10 |
| NPU, 4-bit plain rounding | 16.8% | 0.468 | 0.013 / 0.17 |

The new codes are not better on any column, their text KLD is slightly worse (0.227 against 0.212), and on the
failing reply they give `<|im_end|>` 0.82 against 0.56. They were deleted; the wikitext codes stay.

What the table does and does not say:
- The calibration data is not the cause. Speech in the calibration changes nothing measurable.
- The last column is carried by one or two replies per row, so 24 replies cannot rank the NPU rows against each
  other. It does not single out 4-bit weights (the 8-bit NPU backbone has the same level) or 8-bit activations
  (12 bits change nothing).
- The teacher itself gives `<|im_end|>` up to 4% here and 10% in the failing reply. The choice is a soft spot of
  the model, and any numerical difference can tip a single reply. The guard above is the fix that holds
  whatever the backbone; nothing tested removes the cause.

### The audio encoder on the NPU is not the cause

Every NPU configuration above also runs the audio encoder, projector and depthformer on the NPU at 8 bits, which
the CPU rows do not. The same 24 replies and the failing reply with the two sides swapped:

| Backbone | Audio side | `<\|im_end\|>` at the end of the text, mean / highest | Failing reply |
|---|---|---|---|
| Q4_0 on the CPU | CPU | 0.0002 / 0.002 | 0.007 |
| Q4_0 on the CPU | NPU | 0.0002 / 0.002 | 0.008 |
| NPU, 4-bit GPTQ | NPU | 0.007 / 0.10 | 0.56 |
| NPU, 4-bit GPTQ | CPU | 0.006 / 0.10 | 0.68 |

The lean toward `<|im_end|>` follows the backbone, not the audio side. The next section finds what the leaning
backbones share.

### The lean comes with the weights of the Q8_0 file, mostly through the feed-forward weights of layers 6–11

The failing reply was replayed with parts of the backbone taken off the 4-bit GPTQ codes (`locate.sh`, 22 s per
replay; all lines in `results/early-end-layers.txt`). The number is the chance of `<|im_end|>` at the
end-of-text slot, 0.56 with nothing changed.

| What was changed | `<\|im_end\|>` |
|---|---|
| Nothing | 0.56 |
| The whole backbone on the CPU (Q4_0 file) | 0.016 |
| Feed-forward weights of all layers on the CPU | 0.036 |
| Attention weights of all layers on the CPU | 0.45 |
| Convolution weights of all layers on the CPU | 0.42 |
| Layers 0–5 / 6–11 / 12–17 / 18–23 on the CPU | 0.72 / 0.030 / 0.88 / 0.042 |
| Only layers 0–5 / 6–11 / 12–17 / 18–23 left on the NPU | 0.022 / 0.56 / 0.003 / 0.081 |
| Feed-forward weights of layers 6–11 on the CPU | 0.061 |
| The same weights on the NPU with 8-bit weights from the Q4_0 file | 0.058 |
| The same weights on the NPU with 4-bit weights rounded from the Q4_0 file, no GPTQ codes | 0.073 |
| All weights on the NPU, 4-bit, rounded from the Q4_0 file, no GPTQ codes | 0.005 |

- The feed-forward weights carry it, and layers 6–11 alone are enough to produce the full effect. No single
  layer does: one layer at a time on the CPU gives 0.16 to 0.80, with layers 7, 8 and 22 the lowest.
- It is not one clean defect. Layers 0–5 and 12–17 push the other way: taking them off the codes makes it worse.
- It is not the NPU's arithmetic, not the 8-bit activations and not the 4 bits: the same weights on the NPU at
  4 bits are clean when their values come from the Q4_0 file.

The GPTQ codes were made from the Q8_0 file's weights. Every configuration whose weights come from the Q8_0 file
leans toward `<|im_end|>` on some of the 24 teacher replies, the Q8_0 teacher on the CPU included, and every
configuration whose weights come from the Q4_0 file does not, on the CPU or the NPU, at 4 or 8 bits:

| Configuration | Weights from | `<\|im_end\|>` at the end of the text, mean / highest | First choice differs | Text KLD |
|---|---|---|---|---|
| Q8_0 on the CPU (the teacher) | Q8_0 | 0.0028 / 0.041 | 0% | 0 |
| NPU, 8-bit weights | Q8_0 | 0.0085 / 0.140 | 3.3% | – |
| NPU, 4-bit, rounded | Q8_0 | 0.0132 / 0.172 | 16.8% | – |
| NPU, 4-bit GPTQ codes from the Q8_0 file (the first codes) | Q8_0 | 0.0066 / 0.102 | 15.3% | 0.212 |
| Q4_0 on the CPU | Q4_0 | 0.0002 / 0.002 | 7.8% | – |
| NPU, 8-bit weights | Q4_0 | 0.0001 / 0.001 | 9.3% | – |
| NPU, 4-bit, rounded | Q4_0 | 0.0001 / 0.000 | 19.2% | 0.607 |
| NPU, 4-bit GPTQ codes made from the Q4_0 file | Q4_0 | 0.0000 / 0.000 | 17.7% | 0.345 |
| NPU, mixed codes: Q4_0 file for the feed-forward weights of layers 6–11, Q8_0 file for the rest | both | 0.0004 / 0.007 | 14.4% | 0.229 |
| NPU, `omni-npu` with 8-bit feed-forward weights from the Q4_0 file in layers 6–11 | both | 0.0004 / 0.006 | 13.4% | 0.213 |

So the soft decision is in the model as the Q8_0 file holds it, the 4-bit codes that approximate those weights
keep it and sometimes enlarge it, and the rounding that made the Q4_0 file happens to remove it. Why the Q4_0
rounding removes it is not known; the original weights were not checked.

**Options tried.**

| Codes or weights | Failing reply | 24 replies, mean / highest | Text KLD | Spoken tool calls | Speed |
|---|---|---|---|---|---|
| Codes from the Q8_0 file (the first codes) | 0.56 | 0.0066 / 0.102 | 0.212 | 7/7 | 1.21–1.29× in the conversation |
| Codes from the Q4_0 file | 0.0001 | 0.0000 / 0.000 | 0.345 | not run | the same |
| 8-bit feed-forward weights in layers 6–11 | 0.058 | 0.0004 / 0.006 | 0.213 | not run | 1.12–1.21×, lag up to 390 ms |
| Mixed codes, feed-forward weights of layers 6–11 from the Q4_0 file | 0.036 | 0.0004 / 0.007 | 0.229 | 6/7 | the same |
| Mixed codes, up and down weights of layers 6–11 | 0.066 | 0.0013 / 0.021 | 0.222 | 7/7 | the same |
| **Mixed codes, feed-forward weights of layers 8–11 (now used)** | 0.031 | 0.0004 / 0.006 | 0.222 | 7/7 | 1.20–1.34× |

The six-layer mix lost one tool decision: the spoken question "How many minutes are there in two hours?" called
`set_timer(120)` instead of being answered. Twelve narrower mixes were then screened on the failing reply and the
spoken commands (`mixscan.sh`, lines in `results/early-end-layers.txt`); two kept 7 of 7 and a low `<|im_end|>`,
and the four-layer one was validated in full (`validate.sh`):

- 24 teacher replies: highest `<|im_end|>` at the end of the text 0.006 against 0.102; first choice differs 15.5%
  against 15.3%; text KLD 0.222 against 0.212.
- Seeded realtime runs with the guard off, seeds 1–6, 72 replies: all 72 end with `<|text_end|>` and an
  end-of-audio frame, no `<|im_end|>` inside a speech block; highest chance of `<|im_end|>` at any text slot 0.073.
  The first codes had 2 early endings in 48 replies.
- `agent.sh`: tool calls 7 of 7 spoken and 7 of 7 typed, the seven realtime commands as before (six tool calls,
  the question answered).
- `rteval.sh` with the guard on: 12 replies, none cut off, 2 of 485 words differ, 1.26–1.36× single, 1.20–1.34× in
  the conversation, worst lag 63 ms.

The `omni-npu` configurations use these mixed codes, and the guard stays on. The mix was chosen among twelve on one
failing reply and seven spoken commands, so it is fitted to a small test: the 72 seeded replies and the 24 teacher
replies are the evidence that it holds more widely, and they are still few.

## Limits and what is not done

- **Voice quality is not measured here.** Word errors measure intelligibility. The audio of both rounds is in
  `omni-audio/` on the workstation for listening (not in the repository).
- **Replies that stopped speaking early: cause found, made rare, guarded.** See
  [Replies that stopped speaking early](#replies-that-stopped-speaking-early). The lean comes with the Q8_0 file's
  weights; the mixed GPTQ codes took it from 2 early endings in 48 replies to 0 in 72, at a text KLD of 0.222
  instead of 0.212. Why the Q4_0 file's rounding removes it is not known, and the mix is fitted to a small test.
  The guard (`LFM3A_FINISH_SPEECH=1`) finishes the speech if it still happens.
- **The two-pass option is not validated by ear.** It gives 1.26–1.49× and the same word errors, but the model
  was trained with three passes.
- **The interleaved phase** (six text slots of 40 ms between every twelve audio frames) is still the slowest part:
  about 0.88 s of work per 0.96 s of audio at the start of a session.
- **What is left on the speed side**, none of it done:
  - fewer, larger backbone products (gate and up share their input, as do q, k and v): each product has 37 µs of
    fixed cost, 5.3 ms per step in all; merging needs shared rotation signs, new GPTQ codes and adjacent weights;
  - NPU attention at decode for head size 128, or an 8-bit key/value cache, for long conversations
    (2.5 ms per step per 1000 tokens of context);
  - cap or trim the session context in the server.
- **The GPTQ codes are calibrated on text only** (wikitext-2). Codes calibrated on text plus recorded spoken
  conversations were made and gave no gain (text KLD 0.227 against 0.212, the early ending not less likely), so
  they are not used.
- **Images are slow in this configuration**: 52–88 tokens/s of prompt (CPU 36–40). The vision encoder's attention
  shape is not taken by the NPU. LFM3-VL on its own configuration is faster (`../lfm3-rk3588/npu.md`).
- The two defects seen earlier on the CPU (a spoken question with an image cut off after 8 tokens; an answer about
  an image that was not sent) were not re-examined.
- The model files' license is LFM 1.0; nothing was checked about it here.

## Status and handover

State on 2026-12-25.

**Code.** Branch `feat/lfm3-omni-npu`, pushed. The commits of the early-ending work, oldest first:

| Commit | What |
|---|---|
| `a55433833` | The guard `LFM3A_FINISH_SPEECH=1`; the end-code and end-of-text log `LFM3A_EOS_LOG=1`; reply record and replay `LFM3A_TRACE_OUT` / `LFM3A_TRACE_IN` (`tools/mtmd/mtmd-helper-gen.cpp`) |
| `4eba824f8` | `LLAMA_DUMP_DECODE_INPUTS=<file>` (`src/llama-context.cpp`) and `gptq-w4 --calib-inputs` (`docs/backend/rknpu2-w4a4-sim/gptq-w4.cpp`); codes calibrated on spoken conversations: no gain |
| `0aacbb6cc` | The audio encoder on the NPU is not the cause |
| `4d1ca5cb0` | Layer search: the lean comes with the Q8_0 file's weights, mostly through the feed-forward weights of layers 6–11 |
| `76d6788fa` | The six-layer mix of codes loses one spoken tool decision |
| `75439e5af` | The four-layer mix (layers 8–11) validated and made the codes of the `omni-npu` configurations |

**The order in which it was found**, since some early conclusions were later corrected:

1. First guess: the audio model sampled a stray end-of-audio code. Wrong: the log shows no end frame; the turn
   ends because the backbone writes `<|im_end|>` where `<|text_end|>` belongs.
2. Second guess: the GPTQ codes cause it, to be cured by calibrating on speech. Wrong: codes calibrated on spoken
   conversations were no better, and plain rounding and 12-bit activations showed the same lean.
3. Third guess: something on the NPU side (the audio encoder at 8 bits). Wrong: swapping the audio side between
   CPU and NPU changed nothing.
4. Found: all leaning configurations take their weights from the Q8_0 file; all clean ones take them from the
   Q4_0 file, on the CPU or the NPU, at 4 or 8 bits. The Q8_0 teacher on the CPU has the lean itself (up to 0.04).
5. Cure tried in steps: all codes from the Q4_0 file (clean, but text KLD 0.345); six layers (one tool decision
   lost); four layers (everything passes). The guard stays as a backstop.

**On the board** (`~/omni-tests`, checkout `~/rk-llama.cpp-omni` built from this branch):

| Path | What | Keep |
|---|---|---|
| `w4-gptq/` (702 MB) | GPTQ codes made from the Q8_0 file (the first codes) | yes, `w4-gptq-mix` links into it |
| `w4-gptq-q4/` (702 MB) | GPTQ codes made from the Q4_0 file | yes, `w4-gptq-mix` links into it |
| `w4-gptq-mix/` | 142 links, the codes in use (12 into `w4-gptq-q4`, 130 into `w4-gptq`) | yes |
| `omni-npu.env`, `omni-npu-p2.env`, `omni-npu-c1.env` | The configurations; they point at `w4-gptq-mix` and set the guard | yes |
| `hunt/trace-s3-q4.txt` | The failing reply (recorded with the first codes, `--seed 3`, question 4) | yes, `locate.sh` and `mixscan.sh` replay it |
| `hunt/tq-trace-s{1..4}-q{1..6}.txt` | The 24 teacher replies recorded on `q8cpu` | yes, `replay-teacher.sh` replays them |
| `hunt/*.eos`, `hunt/*.txt` | Logs of every replay and seeded run | may be deleted |
| `calib-inputs.bin` (103 MB), `calq/` | Recorded decoder inputs and the 48 spoken calibration questions | may be deleted (no gain from them) |
| `loc-results.txt`, `mixscan-results.txt`, `validate-*.log`, `agent-*.log`, `rteval-*.log` | Raw outputs; the lines that matter are in `results/` here | may be deleted |

The disk of the board is 99% full (about 950 MB free). The codes made from spoken conversations (`w4-gptq2/`), the
calibration tool built for them (`~/w4sim/gptq-w4-inputs`) and the scan folders were deleted; `~/w4sim/gptq-w4` is
the original tool, without `--calib-inputs`. The production checkout `~/rk-llama.cpp-rebase` and
`~/rk-llama.cpp-lfm3` were not touched.

**Configurations named in the early-ending tables** (`scripts/NAME.env`; `serve.sh NAME` starts one):

| Name | Backbone | Audio and vision side |
|---|---|---|
| `omni-npu` | NPU, 4-bit GPTQ codes, 8-bit activations | NPU, 8-bit |
| `q8cpu` | Q8_0 file on the CPU (the teacher) | CPU |
| `cpu` | Q4_0 file on the CPU | CPU |
| `mmonly` | Q4_0 file on the CPU | NPU, 8-bit |
| `w8a8` / `w8a8-q8` | NPU, 8-bit weights from the Q4_0 / Q8_0 file | NPU, 8-bit |
| `w4a8` / `w4a8-q8` | NPU, 4-bit weights rounded from the Q4_0 / Q8_0 file, no codes | NPU, 8-bit |
| `w4a12-gptq` | NPU, the first codes with 12-bit activations | NPU, 8-bit |

The other names in the result files were made by the scripts from `omni-npu.env` and are gone: `omni-npu-g2`
(codes calibrated on speech), `omni-npu-mmcpu` (audio side on the CPU), `omni-npu-gq4` (codes from the Q4_0
file), `omni-npu-gmix` (six-layer mix), `omni-npu-g811` (four-layer mix, now `omni-npu`), `omni-npu-gud` (up and
down weights of layers 6–11), `omni-npu-f611` / `-fall` (8-bit feed-forward weights in layers 6–11 / all layers).
A trailing `0` means the guard is off.

**Rules the board runs were made under:** one NPU process at a time; `ulimit -n 65536`; `taskset -c 4-7` with four
threads; a server is stopped with `kill $(cat ~/omni-tests/server.pid)`.

**A name that changed meaning.** In `results/early-end-*.txt`, `omni-npu` up to the `validate.sh` part of
`early-end-layers.txt` is the configuration with the first codes. From `75439e5af` on, `omni-npu` uses the mixed
codes. The speed and accuracy tables of the first chapters were measured with the first codes; the same tests with
the mixed codes are `results/realtime-omni-npu-mixed-codes.txt` and `results/agent-omni-npu-mixed-codes.txt`.
`ttseval.sh` (speech synthesis, word errors over 20 runs) and the LFM3 and Gemma guard suites were not rerun with
the mixed codes.

**Open, none of it started:**

- A larger sample. 72 seeded replies and 24 teacher replies is little for an event seen 3 times in about 100
  replies. An overnight run of `validate.sh`-style seeded runs (seeds 7 and up) would say more.
- Why the Q4_0 file's rounding removes the lean. The original weights (safetensors, in Python) were not checked;
  if they lean like the Q8_0 file, this is a property of the model and worth reporting to its authors.
- The mid-sentence case. The guard only acts on `<|im_end|>`; a reply whose text is cut short in the middle of a
  sentence would be spoken as written. Not seen. A guard with a margin (prefer `<|text_end|>` unless `<|im_end|>`
  wins clearly) was not built.
- The guard and the mixed codes were not run on the CPU configurations.
- Listening. Nobody has judged the voice by ear, for either set of codes.

## Reproduce

All scripts are in `scripts/`; copy them to `~/omni-tests` on the board. Results are in `results/`.

| Step | Command (board, in `~/omni-tests`) |
|---|---|
| Build | `scripts/sync.sh` from the repository root (copies changed files, builds `llama-tts`, `llama-server`, `llama-bench`) |
| End-code and end-of-text log of every reply, by seed | `hunt.sh omni-npu <tag> <seeds…>`, then `eosstat.py hunt/<tag>-s<seed>.eos` |
| A reply recorded and replayed on other backbones | `replay.sh <tag> "<seeds>" "<questions>" omni-npu q8cpu w4a8-q8`, then `endstat.py <tag> omni-npu q8cpu w4a8-q8` |
| Decoder inputs of spoken conversations for calibration (30 min) | `calib-record.sh` → `~/omni-tests/calib-inputs.bin`; add `--calib-inputs ~/omni-tests/calib-inputs.bin` to the GPTQ command below |
| Teacher replies replayed on configurations | `replay.sh tq "1 2 3 4" "1 2 3 4 5 6" q8cpu omni-npu …`, then `evalstat.py tq q8cpu omni-npu …` |
| Teacher replies replayed on more configurations (uses the recorded replies) | `replay-teacher.sh <cfg…>`; per reply: `perreply.py tq q8cpu <cfg…>` |
| The failing reply with a part of the backbone on the CPU or another pipeline | `locate.sh <label> CPU 6-11 ffn_`, `locate.sh <label> W8A8_STANDARD all ffn_`; results in `~/omni-tests/loc-results.txt` |
| GPTQ codes from the Q4_0 file (30 min) and the mixed folder | the GPTQ command below with `$M/LFM3-Omni-2B-Q4_0.gguf ~/omni-tests/w4-gptq-q4` and without `--target`; then `codes-mix.sh` → `~/omni-tests/w4-gptq-mix` |
| Another mix screened, then validated | `codes-mix.sh w4-mix-x '<regex>'` or `mixscan.sh <name> '<regex>'`; `validate.sh <cfg> <codes folder>` |
| GPTQ codes (30 min) | `taskset -c 4-7 env OMP_NUM_THREADS=4 ~/w4sim/gptq-w4 $M/LFM3-Omni-2B-Q8_0.gguf ~/omni-tests/w4-gptq --gptq --target $M/LFM3-Omni-2B-Q4_0.gguf --calib-model $M/LFM3-Omni-2B-Q8_0.gguf --calib-text ~/wikitext-2-raw/wiki.train.raw --chunks 64` |
| Speech check | `CFGS="cpu omni-npu" SEEDS="1 2" ./ttseval.sh` |
| Stage times of one sentence | `./bench.sh <tag> 3`, with any switch in front, e.g. `LFM3A_CODEC_FRAMES=1 ./bench.sh c1 3`; `python3 wavdiff.py a.wav b.wav` compares two results |
| Text speed and output hashes | `./serve.sh omni-npu && python3 textgen.py 8099` |
| Text KLD | `./kld.sh cpu omni-npu` |
| Agent tests | `./agent.sh omni-npu` |
| Speech recognition | `./serve.sh omni-npu && ~/venv-lfm3/bin/python asr.py 8099` |
| Spoken questions | `./mkq.sh` (speaks `questions.txt` on the CPU, male voice) |
| Realtime test | `./rteval.sh omni-npu > rt.log; python3 rtscore.py rt.log` |
| Stage profile | `LFM3A_PROF=1 MTMD_ENC_PROF=1 RKNPU_PROFILE=1 bash tts1.sh ~/rk-llama.cpp-omni/build tag -mmdev RKNPU` after sourcing the env file |

Board conventions as in the other documents: `ulimit -n 65536`, `taskset -c 4-7`, 4 threads, one NPU process at a
time. The speech recognizer is `~/haru/speech.cpp/build/speech asr qwen3-asr-0.6b` on the CPU.
