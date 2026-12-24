# LFM3-Omni-2B on the RK3588 NPU: spoken replies faster than real time

**Result (2026-12-24).** LFM3-Omni-2B answers a spoken question with speech on the Orange Pi 5 Ultra (RK3588, 16 GB)
at 1.11–1.23× real time over the `/v1/realtime` endpoint of `llama-server`, with the first audio 0.45–0.7 s after the
user stops speaking. The CPU alone reaches 0.78–0.91×. Plain speech synthesis runs at 1.29× (CPU: 0.89×).

| | CPU (Q4_0, 4 × A76) | NPU (`omni-npu.env`) |
|---|---|---|
| Speech synthesis (`llama-tts`), generation only | 0.89× real time | **1.29×** |
| Words wrongly heard back by a recognizer (20 runs, 352 words; CPU 10 runs, 176 words) | 0 | 2 (0.6%) |
| Realtime spoken reply, six single questions | 0.85–0.89× | **1.14–1.22×** |
| Realtime spoken reply, the same six as one conversation | 0.78–0.91× | **1.11–1.23×** |
| Longest wait a player would have for audio (single / conversation) | 6.1 s / 5.0 s | 0.06 s / 0.41 s |
| First audio after the end of speech | 0.66–0.79 s | 0.45–0.71 s |
| Spoken command → tool call, realtime | 3.0–5.0 s | 1.2–2.7 s |
| Tool calls, 7 commands (spoken / typed) | 7/7, 7/7 | 7/7, 7/7 |
| Speech recognition, 13 recordings, 118 words | 1 word differs ("30%" for "thirty percent") | the same |
| Text KLD against the Q8_0 file on the CPU | 0.170 | 0.212 |
| Peak memory (speech only / with images) | 2.8 / 3.4 GB | 3.0 / 4.8 GB |

"Real time" means the audio is produced as fast as it plays: one speech frame is 80 ms, so real time needs
12.5 frames per second. Nobody has listened to the audio; its quality is judged only by a speech recognizer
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
| `-mmdev RKNPU` (server argument) | Puts the projector file on the NPU |

Files needed on the board: `LFM3-Omni-2B-Q4_0.gguf`, `mmproj-LFM3-Omni-2B-Q8_0.gguf` and the 142 code files in
`~/omni-tests/w4-gptq` (702 MB). The codes are tied to the Q4_0 file by a hash of each tensor. They are not in the
repository; `gptq-w4` makes them in 30 minutes on the board from `LFM3-Omni-2B-Q8_0.gguf` (command in *Reproduce*).

## How the model spends a frame

A reply is a sequence of slots. An audio slot produces one 80 ms frame in three steps:

1. **Depthformer**: three passes of a small 3-layer transformer turn the backbone's hidden state into the 12 codes
   of the frame, plus one small pass that builds the embedding fed back to the backbone.
2. **Audio decoder**: an 8-layer transformer turns the codes into sound.
3. **Backbone step**: the 1.7 B-parameter LFM3 model reads the fed-back embedding and gives the next hidden state.

Over `/v1/realtime` the model interleaves: 6 text tokens, then 12 audio frames, until the text is finished; after
that only audio frames. A text slot is one backbone step with the vocabulary projection.

Time per slot (ms), measured with `LFM3A_PROF=1`:

| | CPU | NPU, first try (4-bit backbone only) | NPU, final |
|---|---|---|---|
| Depthformer | 37 | 40 | 17.8 |
| Audio decoder | 6.1 | 6.0 | 5.9 |
| Backbone step, audio slot | 45 | 43.5 | 35.7 |
| **Audio frame** | **88** | **90** | **59** |
| Backbone step, text slot | – | – | 43 |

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
| Profiles: `LFM3A_PROF=1` (stages per slot and per 500 positions), `MTMD_ENC_PROF=1` (build, inputs, compute per projector call), `GGML_FA_PROF=1` (attention passes) | measurement only | `tools/mtmd/`, `ggml/src/ggml-cpu/ops.cpp` |

`LFM3A_SKIP_HEAD=0` turns the projection skip off. All switches are read from the environment; without them the build
behaves as `feat/lfm3-npu` does.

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

**Realtime replies** (`rteval.sh`): the recognizer's transcript of each of the 12 spoken replies matches the reply's
text (`results/realtime-omni-npu.txt`).

## Realtime test

`rt2.py` streams each spoken question at microphone pace, collects the reply, and checks every audio chunk against
the moment a player that started at the first chunk would need it. "Worst lag" is the longest the player would wait.

| Six questions | NPU speed | NPU worst lag | CPU speed | CPU worst lag |
|---|---|---|---|---|
| One session each | 1.14–1.22× | 1–63 ms | 0.85–0.89× | 0.9–6.1 s |
| One conversation, turns 1–2 | 1.19–1.23× | 7–31 ms | 0.80–0.91× | 0.9–3.9 s |
| One conversation, turns 3–6 | 1.11–1.15× | 176–413 ms | 0.78–0.84× | 2.4–5.0 s |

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

## Limits and what is not done

- **Nobody has listened to the audio.** Word errors measure intelligibility, not voice quality.
- **The margin in the interleaved phase is thin** (about 1.0× at the start of a session and 0.9× at 1500 tokens, while text is still being written). Options not done:
  - compute the depthformer's input projection once per frame instead of three times (about 1.8 ms per frame);
  - NPU attention at decode for head size 128, or an 8-bit key/value cache, for long conversations;
  - cap or trim the session context in the server.
- **The GPTQ codes were calibrated on text only** (wikitext-2). Speech frames were not in the calibration data; the
  speech results above are with these codes.
- **Images are slow in this configuration**: 52–88 tokens/s of prompt (CPU 36–40). The vision encoder's attention
  shape is not taken by the NPU. LFM3-VL on its own configuration is faster (`../lfm3-rk3588/npu.md`).
- The two defects seen earlier on the CPU (a spoken question with an image cut off after 8 tokens; an answer about
  an image that was not sent) were not re-examined.
- The model files' license is LFM 1.0; nothing was checked about it here.

## Reproduce

All scripts are in `scripts/`; copy them to `~/omni-tests` on the board. Results are in `results/`.

| Step | Command (board, in `~/omni-tests`) |
|---|---|
| Build | `scripts/sync.sh` from the repository root (copies changed files, builds `llama-tts`, `llama-server`, `llama-bench`) |
| GPTQ codes (30 min) | `taskset -c 4-7 env OMP_NUM_THREADS=4 ~/w4sim/gptq-w4 $M/LFM3-Omni-2B-Q8_0.gguf ~/omni-tests/w4-gptq --gptq --target $M/LFM3-Omni-2B-Q4_0.gguf --calib-model $M/LFM3-Omni-2B-Q8_0.gguf --calib-text ~/wikitext-2-raw/wiki.train.raw --chunks 64` |
| Speech check | `CFGS="cpu omni-npu" SEEDS="1 2" ./ttseval.sh` |
| Text KLD | `./kld.sh cpu omni-npu` |
| Agent tests | `./agent.sh omni-npu` |
| Speech recognition | `./serve.sh omni-npu && ~/venv-lfm3/bin/python asr.py 8099` |
| Spoken questions | `./mkq.sh` (speaks `questions.txt` on the CPU, male voice) |
| Realtime test | `./rteval.sh omni-npu` |
| Stage profile | `LFM3A_PROF=1 MTMD_ENC_PROF=1 RKNPU_PROFILE=1 bash tts1.sh ~/rk-llama.cpp-omni/build tag -mmdev RKNPU` after sourcing the env file |

Board conventions as in the other documents: `ulimit -n 65536`, `taskset -c 4-7`, 4 threads, one NPU process at a
time. The speech recognizer is `~/haru/speech.cpp/build/speech asr qwen3-asr-0.6b` on the CPU.
