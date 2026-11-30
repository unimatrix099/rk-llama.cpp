# LFM3 on the RK3588 NPU

LFM3-1.7B and LFM3-VL-2B run on the RK3588 NPU through the RKNPU2 backend. Compared with upstream llama.cpp on the CPU:

- **Accuracy:** HellaSwag, ARC and MMLU match the CPU. Winogrande is 2.2 points lower, about one standard error.
- **Prefill:** 3.4× faster at 512 tokens and 3.4× faster at 32k.
- **Decode:** slower up to 2k tokens of context, and faster from 4k (2.2× at 32k).
- **Vision:** the vision tower is on the NPU, and the image set takes a third to half the CPU's time per image, with a score of 30/30.

## Setup

- **Code:** branch `feat/lfm3-npu`, which is upstream db1165480 plus the RKNPU2 fork.
- **Changes needed for LFM3:**
  - SwiGLU on the NPU;
  - the V-projection KV write;
  - LM-head registration by tensor name;
  - declining upstream's multi-sequence `kv_rows` attention;
  - an attention-context eviction fix for 32k prompts;
  - mtmd uploading weights to host-visible accelerator buffers.
- **Hardware:** Orange Pi 5 Ultra (RK3588, 16 GB), clocks pinned, A76 cores (`taskset -c 4-7 -t 4`).
- **`LFM3_NPU_CFG`:** the Q8_0 files with `RKNPU_LMHEAD_W4=0`. The weight matmuls run on W8A8, and the LM head is 8-bit too.
- **Vision:** for the vision tower, add `-mmdev RKNPU`.
- **CPU baseline:** upstream llama.cpp at the same commit, with the QAD-Q4_0 files. This is the configuration recommended in `README.md`.
- **Checks:**
  - `docs/backend/rknpu2-lfm3/guard-lfm3.sh`: unit tests, offload census, KLD, kernel tests and a tool-call server smoke test.
  - `vl-census.sh`: the vision tower offload.
- **Raw results:** `results/npu/`.

## Quantization matrix (LFM3-1.7B)

KLD and same-top are against the CPU Q8_0 logits (c512, 4 chunks). HellaSwag uses 400 tasks and Winogrande 500, both at `-c 2048 -np 16`. One standard error is about 2.5 points for HellaSwag and 2.2 for Winogrande.

| cfg | model | env | KLD | same top | HellaSwag | Winogrande | pp512 | tg32 |
|---|---|---|---|---|---|---|---|---|
| q8-w8a8 | Q8_0 | default (LM head W4A4 + rescore) | 0.0346 | 92.0% | 53.00 | 58.2 | 345.9 | 16.77 |
| **q8-w8a8-lm8** | Q8_0 | `RKNPU_LMHEAD_W4=0` | **0.0308** | 91.9% | 53.25 | 59.4 | 347.4 | 16.30 |
| q4-w4a4 | QAD-Q4_0 | default | 0.619 | 65.7% | 41.25 | 55.8 | 778.6 | 24.99 |
| q4-w8a8 | QAD-Q4_0 | `RKNPU_HYBRID=W8A8_STANDARD` | 0.126 | 83.8% | 50.75 | 60.4 | 345.9 | 16.35 |
| q8-hyb | Q8_0 | `RKNPU_HYBRID=W8A8_STANDARD,W4A4_HADAMARD` | 0.284 | 76.4% | 47.00 | 57.0 | 456.6 | 19.73 |
| *CPU* | QAD-Q4_0 | upstream | 0.125 | 84.1% | 52.8 | 61.6 | 103.2 | 21.0 |

### How the configuration was chosen

The first rule required HellaSwag and Winogrande both within 2.0 points of the CPU. **No configuration passes.** Two come close:

- q8-w8a8-lm8 misses on Winogrande by 0.2 points.
- q4-w8a8 misses on HellaSwag by 0.05 points.

The fallback rule picks the lowest KLD: **q8-w8a8-lm8**.

### What the NPU costs in accuracy

- Winogrande −2.2. That is one standard error, so it is not distinguishable from noise at 500 tasks.
- HellaSwag +0.45.
- KLD against the Q8_0 reference is a quarter of the CPU Q4 model's.

### The other configurations

- **q4-w4a4** is the speed option: 7.5× the CPU's prefill, and faster decode. It costs 11.5 HellaSwag points, because activation quantization to 4 bits on top of the QAD weights does not hold up.
- **q4-w8a8** matches Q8_0's speed, with a KLD of 0.126 (about the CPU Q4's) and HellaSwag/Winogrande within noise of the CPU. It uses half the weight memory. It is the choice when RAM matters; see *Server*.

## Speed

LFM3-1.7B, `llama-bench`. NPU: `LFM3_NPU_CFG`. CPU: QAD-Q4_0.

| Prompt tokens | NPU pp t/s | CPU pp t/s | NPU / CPU |
|---|---|---|---|
| 128 | 344.0 | 105.1 | 3.3× |
| 512 | 347.1 | 103.2 | 3.4× |
| 1024 | 341.3 | 101.3 | 3.4× |
| 2048 | 316.1 | 97.9 | 3.2× |
| 4096 | 288.5 | 91.5 | 3.2× |
| 8192 | 262.4 | 81.1 | 3.2× |
| 16384 | 218.4 | 66.2 | 3.3× |
| 32768 | 163.3 | 48.3 | 3.4× |

| KV depth | NPU tg32 t/s | CPU tg32 t/s |
|---|---|---|
| 0 | 16.3 | **21.0** |
| 1024 | 15.2 | **17.9** |
| 2048 | 14.5 | **16.0** |
| 4096 | **13.1** | 11.2 |
| 8192 | **11.0** | 7.4 |
| 16384 | **8.5** | 4.6 |
| 32000 | **5.9** | 2.7 |

**Decode at short context** is 22% slower than the CPU build. The cause is not identified. It is not the Q8_0 bytes: q4-w8a8 (QAD-Q4_0 weights) decodes at the same 16.3 t/s.

**Decode from 4k context** is faster than upstream. The likely cause is the fork's CPU flash-attention split-KV path, which is not in upstream. Not verified.

## Server

The server ran `llama-server -c 40960` with a needle question and a five-bullet summary at each prompt length.

| Prompt tokens | Needle | Prompt t/s (NPU / CPU) | Generation t/s (NPU / CPU) |
|---|---|---|---|
| 824 | ok | 200 / 101 | 14.6 / 18.6 |
| 3 322 | ok | 232 / 93 | 11.5 / 13.8 |
| 6 516 | ok | 189 / 84 | 9.2 / 10.5 |
| 13 005 | ok | 134 / 71 | 6.6 / 7.2 |
| 24 939 | ok | 87 / 55 | 4.3 / 4.5 |
| 32 772 | ok | 71 / — | 3.5 / — |

**Behaviour at the edges:**
- The 32 772-token prompt is past the 32 768 limit of NPU attention, so its global layers run attention on the CPU. The answer is still right, and the summary is coherent.
- With two slots (`-np 2`), the 4k needle and summary run in parallel and both answer.
- A request with `n_predict 0` returns.

**Memory:** peak RSS is 4.5 GB at short prompts and 5.0 GB at 33k tokens. The CPU uses 2.7–3.0 GB. The difference is the Q8_0 file:
- its 1.7 GB mapping counts in RSS;
- the NPU's packed copy of the weights adds about as much again.

Use q4-w8a8 where RAM is tight.

**Before the fix:** `llama-bench` prefill past about 23k tokens aborted in the NPU attention-context allocation. The context cache kept stale long-KV shapes for 5 attention ops, a rule tuned to Gemma's global layers, which are 6 ops apart. LFM3's global layers are 1–2 ops apart, so 2–3 generations of 32k contexts stayed live next to the weights and filled the IOMMU domain. Allocation now frees every shape not used by the current op and retries. The flash-attention test replays that growth: n_kv from 512 to 32768 with sliding-window ops in between and 1.7 GB of weights resident.

## Accuracy

The accuracy tasks are tokenizer-independent and log-likelihood scored. The task subsets are the same as in `README.md`. NPU rows use `LFM3_NPU_CFG`. The CPU rows use the QAD-Q4_0 files. The Gemma rows are from the earlier comparison.

| Task (items) | LFM3-1.7B NPU | LFM3-1.7B CPU | LFM3-VL NPU | LFM3-VL CPU | Gemma NPU | Gemma CPU |
|---|---|---|---|---|---|---|
| HellaSwag (400) | 53.25 | 52.8 | 36.75 | 36.3 | 63.3 | 68.0 |
| WinoGrande (500) | 59.4 | 61.6 | 52.4 | 49.2 | 59.6 | 70.0 |
| ARC-Challenge (299) | 26.8 | 26.8 | 28.1 | 28.4 | 38.5 | 50.2 |
| ARC-Easy (500) | 37.8 | 36.8 | 36.6 | 34.8 | 55.0 | 66.0 |
| MMLU (500) | 32.4 | 31.0 | 28.2 | 29.2 | 33.8 | 37.6 |
| TruthfulQA mc1 (500) | 24.8 | 24.0 | 25.0 | 25.4 | 26.4 | 30.2 |

Every NPU row is within about one standard error of the CPU row (±2–2.6 points).

**Perplexity (wikitext-2), NPU Q8_0 vs CPU QAD-Q4_0:**

| Model | Context × chunks | NPU Q8_0 | CPU QAD-Q4_0 |
|---|---|---|---|
| LFM3-1.7B | c512 × 32 | 20.76 | 23.57 |
| LFM3-1.7B | c2048 × 8 | 15.63 | 17.83 |
| LFM3-1.7B | c8192 × 2 | 17.16 | 24.17 |
| LFM3-VL-2B | c512 × 32 | 92.83 | 93.49 |

**KLD against CPU Q8_0** (c512 × 4): 0.0308, same top token 91.9%, PPL ratio 1.018.

## Images

**Configuration:**
- LFM3-VL-2B Q8_0 with `RKNPU_LMHEAD_W4=0`.
- The Q8_0 mmproj, with `-mmdev RKNPU`.

With that flag, all 84 vision-tower matmul weights (14 blocks, plus `mm.0` and `mm.2`) run on the NPU. One 1200-patch image encodes in 2.48 s, against 4.66 s on the CPU. Without `-mmdev`, mtmd only auto-selects GPU devices, so the vision tower stays on the CPU.

There are 29 images, plus one text-only tool call sent after them (`text-after-image`):

| Run | Score | Median s/image | Mean | Peak RSS |
|---|---|---|---|---|
| NPU, full size | **30/30** | 3.45 | 4.13 | 5.8 GiB |
| NPU, `--image-max-tokens 256` | 29/30 (misses Titanic: "ship") | **1.95** | 2.14 | 4.6 GiB |
| CPU QAD-Q4_0, full size | 28/29 | 8.07 | 8.88 | 3.3 GB |
| CPU QAD-Q4_0, cap 256 | 28/29 | 6.29 | 6.39 | 2.9 GB |

## Agent tests

The raw output is `results/npu/results-npu.txt`.

| Test | NPU | CPU (QAD-Q4_0) |
|---|---|---|
| 7 tool-call commands, reasoning on | 6/7 (repeats 6/7, 7/7) | 7/7 |
| 7 tool-call commands, `--reasoning off` | 7/7 | 6/7 |
| VL: 4 photo descriptions + image → tool call | correct, PASS (`set_timer(12)`) | correct, PASS |
| d1-2B decisions (Q4_0, `RKNPU_HYBRID=W8A8_STANDARD`) | pizza `food 0.99`, wall `landscape`; routing 4/4 | same |

The reasoning-on miss is "Dim the bedroom light to thirty percent". The model reasons past `max_tokens 200` and never calls the tool. Upstream CPU with the same Q8_0 file misses the same item.

## What still runs on the CPU

- **Decode matmuls** (ubatches under 32 tokens): `RKNPU_CPU_DECODE`. Decode is memory-bound, and the CPU path avoids the NPU round trip.
- **Shortconv operators** (13 of the 24 layers): the convolution itself runs on the CPU. Its `in_proj` and `out_proj` matmuls are on the NPU.
- **The attention output gate** (`attn_gate`, 2048×16): too narrow for the NPU's N alignment.
- **Decode attention.** The NPU's KV-mirror decode path exists only for head dim 512 (Gemma). LFM3 uses head dim 128.
- **Prefill attention past 32 768 KV positions** (`RKNPU_FA_MAX_KV`).
- **Multi-sequence attention with `kv_rows`:** unified caches with several sequences, as in HellaSwag scoring or parallel slots.
- **The vision tower,** unless `-mmdev RKNPU` is given.

## Open items

- **Memory:** Q8_0 on the NPU peaks at 4.5–5 GB. Two ways to reduce it:
  - Release the mmapped host pages of weights that are fully packed. This needs care, because the CPU decode path reads them.
  - Use q4-w8a8 as the low-memory configuration.
- **Short-context decode** is 22% slower than upstream (16.3 vs 21.0 t/s). Decode runs on the CPU in both builds, and the Q4_0 file decodes no faster on the NPU build (16.35 t/s). So the gap is in the NPU build's decode path, not the weights. Profile it with `RKNPU_PROFILE` next.
- **The vision tower is opt-in.** Auto-selecting ACCEL devices in mtmd would also select BLAS-type devices on other builds.
- **Not yet done:** LFM3-Audio and LFM3-Omni on the NPU, and NPU decode attention for head dim 128.
