# LFM3 vs Gemma-4 E4B on the RK3588 (Orange Pi 5 Ultra)

Date: 2026-11-29. Separate research note, not part of `docs/handover/`.

The question: how do Liquid AI's new LFM3 models (released 2026-10-27), run on the CPU with upstream llama.cpp,
compare in speed and accuracy with the production Gemma-4 E4B setup on the RKNPU2 fork? The comparison covers
text and image models. The voice and omni models were tested only for agent use (see the appendix); a full Omni test
is still to do.

## Summary

| Use | Best choice | Why |
|---|---|---|
| Images (OCR, counting, charts, photos) | **LFM3-VL-2B with `--image-max-tokens 256`** | 28/29 on the image set at 6.3 s per image and 2.9 GB, against Gemma's 22–24/29 at about 10 GB |
| Text knowledge and reasoning | **Gemma E4B** | 10–25 points ahead of LFM3 on ARC, HellaSwag and MMLU. LFM3 is near chance (25%) on ARC-Challenge and TruthfulQA |
| Short commands and tool calls | **LFM3-1.7B** | 21 t/s generation (Gemma on the NPU: 9.8), tool calls 7/7, 3 GB |
| Long context (>12k tokens) | Gemma E4B on the NPU | LFM3 generation drops to 4.6 t/s at 16k and 2.7 t/s at 32k; Gemma on the NPU keeps 6.5 t/s at 32k |

The fork's NPU path (W4A4) costs Gemma **5–12 points** on the benchmarks compared with the same Q4_0 model on the
CPU. The handover documents report only perplexity (27.14) and KLD (0.61), which hide this.

**LFM3 on the NPU** (branch `feat/lfm3-npu`, Q8_0 on W8A8): accuracy matches the CPU within noise except Winogrande
(3.4 points lower), prefill is 3.4× faster (347 vs 103 t/s at 512 tokens, 163 vs 48 at 32k), and decode is 16.3 vs 21.0 t/s
at short context and 5.9 vs 2.7 at 32k. The default `llama-server` answers prompts up to 32 772 tokens. LFM3-VL with the
vision tower on the NPU scores 30/30 at 3.38 s per image. See [npu.md](npu.md); the engineering record (changes, tests,
how to re-run) is [docs/backend/rknpu2-lfm3/README.md](../../backend/rknpu2-lfm3/README.md).

## Setup

- **Board:**
  - Orange Pi 5 Ultra (RK3588, 16 GB), Armbian 26.8, kernel 6.1.115-vendor-rk35xx, RKNPU driver 0.9.8.
  - Clocks pinned with `~/rk3588-scripts/fix_freq_rk3588.sh`.
  - Everything runs on the A76 cores (`taskset -c 4-7`, `-t 4`).
- **LFM3:**
  - Upstream llama.cpp `db11654` (2026-11-29), CPU only. The fork has no `lfm3` architecture.
  - Text: `LFM3-1.7B-QAD-Q4_0.gguf` (Q8_0 used as the KLD reference).
  - Vision: `LFM3-VL-2B-QAD-Q4_0.gguf` with `mmproj-LFM3-VL-2B-Q8_0.gguf`.
- **Gemma (NPU):**
  - `gemma-4-E4B-it-Q4_0-ggmlorg.gguf` on this fork, `main` at `bafaa6a40` (build `~/rk-llama.cpp-rebase`).
  - Vision projector `mmproj-gemma-4-E4B-it-Q8_0.gguf`.
- **Gemma (CPU):** the same files on upstream `db11654`, as the reference without the NPU.
- **Gemma speed:** the production figures in `docs/backend/RKNPU2-production.md` (same board, same build). These
  were not re-measured. Gemma accuracy and image results were measured in this run.
- **Server flags:** `--reasoning off` for LFM3. LFM3-VL otherwise spends all its output tokens thinking and returns
  empty answers.

## Speed: LFM3-1.7B (CPU) vs Gemma E4B (NPU)

`llama-bench`; prompt processing with `-r 2`, or `-r 1` at 8k and above; generation of 32 tokens at a given KV depth.

| Prompt tokens | LFM3 pp (t/s) | Gemma NPU pp (t/s) |
|---|---|---|
| 128 | 105.1 | 201 |
| 512 | 103.2 | 299 |
| 1024 | 101.3 | |
| 2048 | 97.9 | |
| 4096 | 91.5 | |
| 8192 | 81.1 | |
| 16384 | 66.2 | |
| 32768 | 48.3 | 136 |

| KV depth | LFM3 tg (t/s) | Gemma NPU tg (t/s) |
|---|---|---|
| 0 | **21.0** | 9.76 |
| 1024 | 17.9 | |
| 2048 | 16.0 | |
| 4096 | 11.2 | |
| 8192 | 7.4 | |
| 16384 | 4.6 | |
| 32000 | 2.7 | **6.50** |

LFM3 generation slows with depth much faster than the attention-light architecture suggested. On this CPU it
falls below the NPU Gemma at about 12k tokens of context.

### Server: long document with a planted code, then a summary

This uses the same generator and seed as the Gemma production test (`prodtest.sh`): wikitext with the line
`the secret access code is XXXX-nnnn` inserted at the middle. LFM3-1.7B ran with `-c 40960`.

| Prompt tokens | Prompt t/s | Generation t/s | Code found | Needle wall time | Peak RSS |
|---|---|---|---|---|---|
| 824 | 100.8 | 18.6 | yes | 8.5 s | 2.7 GB |
| 3322 | 93.0 | 13.8 | yes | 36 s | 2.7 GB |
| 6516 | 84.4 | 10.5 | yes | 78 s | 2.7 GB |
| 13005 | 71.1 | 7.2 | yes | 184 s | 2.8 GB |
| 24939 | 55.3 | 4.5 | yes | 452 s | 3.0 GB |

Gemma on the NPU found 10/10 codes on prompts of 784–24,767 tokens. Because LFM3's tokenizer packs more text per
token, the same document is about 20% fewer tokens for LFM3.

## Text accuracy

Every item is scored by log-likelihood in `llama-perplexity`, with the same task subsets for every model, so the
numbers compare across models with different tokenizers. Wikitext perplexity does not.

| Task (items) | LFM3-1.7B | LFM3-VL-2B | Gemma NPU | Gemma CPU |
|---|---|---|---|---|
| HellaSwag (400) | 52.8 | 36.3 | 63.3 | **68.0** |
| WinoGrande (500) | 61.6 | 49.2 | 59.6 | **70.0** |
| ARC-Challenge (all 299) | 26.8 | 28.4 | 38.5 | **50.2** |
| ARC-Easy (500) | 36.8 | 34.8 | 55.0 | **66.0** |
| MMLU (500) | 31.0 | 29.2 | 33.8 | **37.6** |
| TruthfulQA mc1 (500) | 24.0 | 25.4 | 26.4 | **30.2** |

The standard error is about ±2–2.9 points per cell.

### Perplexity and KLD

| | Value |
|---|---|
| LFM3-1.7B QAD-Q4_0, wikitext PPL, c512 × 32 / c2048 × 8 / c8192 × 2 | 23.57 / 17.83 / 24.17 |
| LFM3-VL-2B QAD-Q4_0, PPL c512 × 32 | 93.49 |
| LFM3-1.7B QAD-Q4_0 vs Q8_0, c512 × 4: KLD / same top token / PPL ratio | 0.125 / 84.1% / 1.119 |
| Gemma NPU (handover guard): KLD / same top token | 0.612 / 71.0% |

LFM3's quantization-aware Q4_0 is a mild loss. The NPU path's KLD is five times larger, which matches the drop in
the task scores.

### Reading the text results

- LFM3-1.7B is roughly at chance on ARC-Challenge, MMLU and TruthfulQA. Log-likelihood multiple choice can
  undersell small chat-tuned models, but the gap to Gemma is too large to explain that way. Use it for routing,
  tool calls and short replies, not for knowledge.
- LFM3-VL-2B is weaker than LFM3-1.7B on text (HellaSwag 36, PPL 93). Use it only for image questions.
- On WinoGrande the NPU Gemma (59.6) falls below LFM3-1.7B (61.6). On the CPU Gemma scores 70.0.

## Image accuracy

`scripts/mkimages.py` builds 29 items with exact answers:

- 9 OCR: 6 codes and 3 price signs
- 6 counting
- 4 colour
- 4 bar charts
- 6 real photos

`scripts/imgeval.py` sends each one to llama-server with `-c 8192`, temperature 0, 64 max tokens and no prompt cache,
then scores it by case- and space-insensitive substring match.

| | Total | OCR | Count | Colour | Chart | Photo | Median s/image | Mean s/image | Peak RSS |
|---|---|---|---|---|---|---|---|---|---|
| LFM3-VL-2B, full size | **28/29** | 9/9 | 6/6 | 4/4 | 4/4 | 5/6 | 8.07 | 8.88 | 3.3 GB |
| LFM3-VL-2B, `--image-max-tokens 256` | **28/29** | 9/9 | 5/6 | 4/4 | 4/4 | 6/6 | **6.29** | 6.39 | 2.9 GB |
| Gemma E4B, NPU (fork) | 22/29 | 9/9 | 1/6 | 4/4 | 3/4 | 5/6 | 6.34 | 7.68 | 10.1 GB |
| Gemma E4B, CPU (upstream) | 24/29 | 9/9 | 1/6 | 4/4 | 4/4 | 6/6 | 9.95 | 11.54 | 9.1 GB |

What the misses were:

- **Gemma counting:** it overcounts every time it misses: 3→5, 4→5, 5→7, 6→7, 7→9 on the CPU. On the NPU the counts are
  further off (3→6, 6→13, 7→11).
- **Gemma NPU, other misses:** it misread one bar value (43 as 31). On the Singapore photo it said "a city skyline"
  without naming the city.
- **LFM3-VL:**
  - At full size it described the Titanic poster's couple but not the ship.
  - At the 256 cap it counted 5 circles as 6.

## Appendix: agent tests (LFM3 family, CPU, upstream `db11654`)

These were run before the comparison, aimed at a voice and image home-agent use. Raw logs are in
`results/agent-*.txt`.

| Model | Test | Result |
|---|---|---|
| All LFM3 models | pp512 / tg128 | about 103 / 20.6 t/s (d1: 100.8 / 20.0) |
| LFM3-1.7B | 7 tool-call commands | 7/7 with reasoning on (3–10 s each); 6/7 with `--reasoning off` (1.2–2 s each) |
| LFM3-VL-2B | 4 photo descriptions, `--reasoning off` | correct. Per image: 13–22 s full size, 6–7 s at cap 256, 3–6 s at cap 128 (still correct) |
| LFM3-VL-2B | image + instruction → tool call | PASS (`set_timer(12)`) |
| LFM3-d1-2B | `/v1/systemone` image decisions | about 7.5 s per image; text intent routing 4/4 at about 0.6 s |
| LFM3-Audio-2B | `/tts` | 24 kHz; 1.3–1.5 s to synthesize 1 s of speech |
| LFM3-Omni-2B | spoken commands → tool calls (chat API) | 7/7, 1.3–2.4 s (first request 4.8 s) |
| LFM3-Omni-2B | `/v1/realtime` tool calls | correct calls, 3.7–4.8 s after end of speech (fresh session each) |
| LFM3-Omni-2B | `/v1/realtime` spoken reply | first audio 0.64 s after end of speech; generation 1.2× slower than real time |
| LFM3-Omni-2B | images | correct at full size; at cap 256 it invented a bird |

Problems seen with Omni:

- A spoken question together with an image (chat API) was cut off after 8 tokens.
- On `/v1/realtime`, where no image is sent, it answered "baked potato" to a question about an image it did not
  have.

Peak RSS was 3.5 GB.

## Problems found while running the benchmarks

- **`llama-perplexity --multiple-choice` stops early.**
  - When a task has more answers than `-np` (default 4), it logs
    `task N requires a higher -np|--parallel value` and stops, but still exits 0.
  - In the first run this cut ARC-Challenge at 210 tasks, ARC-Easy at 284 and TruthfulQA at 5.
  - All ARC and TruthfulQA numbers above come from reruns with `-np 16` (`scripts/rerun-mc.sh`).
- **`std::bad_alloc` when n_ctx × n_vocab × 4 bytes reaches 2 GiB.**
  - This happened with LFM3 at `-c 4096` (128K vocabulary) and with Gemma at `-c 2048` (262K vocabulary).
  - Lowering n_ctx works around it: Gemma's reruns used `-c 1024 -np 16` (`scripts/rerun-gemma.sh`).
  - n_ctx only changes how tasks are packed into batches, not the scores.
- **LFM3-VL needs `--reasoning off`.** Without it, a 64–120 token budget is spent entirely on thinking.

## Files

- `scripts/suite.sh`: the main comparison. Its stages are `dl pp tg server ppl kld tasks-lfm tasks-vl images
  tasks-gemma-npu tasks-gemma-cpu`. Paths are those of the board's home directory.
- `scripts/rerun-mc.sh`, `scripts/rerun-gemma.sh`: ARC and TruthfulQA reruns with `-np 16`.
- `scripts/mkimages.py`, `scripts/imgeval.py`: build the image set and score it.
- `scripts/lfm3test.py`, `scripts/rt.py`, `scripts/run_all.sh`: the agent tests. `rt.py` is the `/v1/realtime`
  WebSocket client.
- `results/`: llama-bench JSON, `server-lfm.json`, `img-*.json` (each image's answer), `kld-lfm.txt`,
  `progress.txt` (the run log with image scores), `accuracy-final-lines.txt` (the final lines of every perplexity
  and task log; `task-*-np16` are the reruns that count, while plain ARC and TruthfulQA logs are the truncated first
  runs), and the agent-test logs.
- The full logs, including all `task-*.txt` and reruns `task-*-np16.txt`, are on the board in
  `~/bench-logs/2026-11-29-lfm3/`.

Benchmark data:

- `ikawrakow/validation-datasets-for-llama.cpp`: ARC, MMLU and TruthfulQA `.bin` files.
- `ikawrakow/winogrande-eval-for-llama.cpp`.
- `klosax/hellaswag_text_data`.

All are kept on the board in `~/eval-data/`.

## License note

LFM3 is under the LFM Open License v1.0, which is free only for organisations with under $10M annual revenue.
Check this before any commercial use.
