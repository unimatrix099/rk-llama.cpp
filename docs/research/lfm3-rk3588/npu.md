# LFM3 on the RK3588 NPU

LFM3-1.7B and LFM3-VL-2B run on the RK3588 NPU through the RKNPU2 backend. Compared with upstream llama.cpp on the CPU:

- **Accuracy:** HellaSwag, ARC, MMLU and TruthfulQA match the CPU. Winogrande is 3.4 points lower, about 1.5 standard errors.
- **Prefill:** 3.4× faster at 512 tokens and 3.4× faster at 32k.
- **Decode:** slower up to 2k tokens of context, and faster from 4k (2.2× at 32k).
- **Server:** the default `llama-server` answers prompts up to 32 772 tokens, with 2.1–3.3× the CPU's prompt speed.
- **Vision:** the vision tower is on the NPU, and the image set takes a third to half the CPU's time per image, with a score of 30/30.

## Setup

- **Code:** branch `feat/lfm3-npu`, which is upstream db1165480 plus the RKNPU2 fork.
- **Changes needed for LFM3:**
  - SwiGLU on the NPU;
  - the V-projection KV write;
  - LM-head registration by tensor name;
  - declining upstream's multi-sequence `kv_rows` attention, and keeping the dense-mask attention on the NPU in its place (llama asks the accelerator before choosing `kv_rows`);
  - an attention-context eviction fix for 32k prompts, and the attention contexts in their own IOMMU domain;
  - mtmd uploading weights to host-visible accelerator buffers.
- **Hardware:** Orange Pi 5 Ultra (RK3588, 16 GB), clocks pinned, A76 cores (`taskset -c 4-7 -t 4`).
- **`LFM3_NPU_CFG`:** the Q8_0 files with `RKNPU_LMHEAD_W4=0`. The weight matmuls run on W8A8, and the LM head is 8-bit too.
- **Vision:** for the vision tower, add `-mmdev RKNPU`.
- **CPU baseline:** upstream llama.cpp at the same commit, with the QAD-Q4_0 files. This is the configuration recommended in `README.md`.
- **Checks:**
  - `docs/backend/rknpu2-lfm3/guard-lfm3.sh`: unit tests, offload census (also with a unified KV cache), KLD, kernel tests (flash attention, RoPE, GLU, fused FFN), a ~26k-token prompt through the default server, and a tool-call server smoke test.
  - `vl-census.sh`: the vision tower offload.
- **Raw results:** `results/npu/`.
- **Engineering record** (every change, test and benchmark command): [`docs/backend/rknpu2-lfm3/README.md`](../../backend/rknpu2-lfm3/README.md).

## Quantization matrix (LFM3-1.7B)

KLD and same-top are against the CPU Q8_0 logits (c512, 4 chunks). HellaSwag uses 400 tasks and Winogrande 500, both at `-c 2048 -np 16`. One standard error is about 2.5 points for HellaSwag and 2.2 for Winogrande.

The matrix's HellaSwag and Winogrande ran before the `kv_rows` fix, so their attention ran on the CPU and only the weight matmuls differ between rows. With NPU attention, the chosen configuration scores 53.50 and 58.2 (see *Accuracy*).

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

- Winogrande −3.4 with NPU attention (−2.2 with the attention on the CPU). That is about 1.5 standard errors: probably a small real loss, but 500 tasks cannot tell.
- HellaSwag +0.7.
- KLD against the Q8_0 reference is a quarter of the CPU Q4 model's.

### The other configurations

- **q4-w4a4** is the speed option: 7.5× the CPU's prefill, and faster decode. It costs 11.5 HellaSwag points. [w4a4-accuracy.md](w4a4-accuracy.md) breaks the loss down: about half is the 4-bit activations (a mathematical limit), about half the re-rounding of the weights. GPTQ-rounded weights (`RKNPU_W4_CODES`, made offline by `gptq-w4`) fix much of the weight share at unchanged speed: KLD 0.704 → 0.440, HellaSwag +3.1 points on 3000 paired tasks (41.57 → 44.70, p = 7e-6), WinoGrande unchanged (54.78 vs 54.62, all 1267 tasks). Finer activation scales (`RKNPU_W4A4_KSEG`) were measured and rejected: they cost more prefill than switching to 8-bit compute. Mixed precision (`RKNPU_W8A8_NAMES=ffn_down` with GPTQ) is a middle point: KLD 0.322 at 418 / 21.3 t/s.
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

**Decode from 4k context** is faster than upstream. The likely cause is the fork's CPU flash-attention split-KV path, which is not in upstream. Not verified. The server's decode speeds follow the same curve (6.8 t/s after a 24 939-token prompt, between the bench's 8.5 at 16k and 5.9 at 32k).

## Server

The server ran `llama-server -c 40960` with a needle question and a five-bullet summary at each prompt length. That is the default server: 4 slots on one unified KV cache.

| Prompt tokens | Needle | Prompt t/s (NPU / CPU) | Generation t/s (NPU / CPU) |
|---|---|---|---|
| 824 | ok | 207 / 101 | 15.1 / 18.6 |
| 3 322 | ok | 274 / 93 | 13.3 / 13.8 |
| 6 516 | ok | 260 / 84 | 11.6 / 10.5 |
| 13 005 | ok | 228 / 71 | 9.3 / 7.2 |
| 24 939 | ok | 183 / 55 | 6.8 / 4.5 |
| 32 772 | ok | 160 / — | 5.7 / — |

The first draft of this table (prompt 200 → 71 t/s, generation 14.6 → 3.5 t/s) was measured with the attention on the CPU; see *Before the fixes*.

**Behaviour at the edges:**
- The 32 772-token prompt is past the 32 768 limit of NPU attention, so its global layers run attention on the CPU. The answer is still right, and the summary is coherent.
- With two slots (`-np 2`), the 4k needle and summary run in parallel and both answer.
- A request with `n_predict 0` returns.

**Memory:** peak RSS is 4.5 GB at short prompts, 5.9 GB at 25k tokens and 6.8 GB at 33k. The CPU uses 2.7–3.0 GB. The difference:
- the Q8_0 file's 1.7 GB mapping counts in RSS;
- the NPU's packed copy of the weights adds about as much again;
- the NPU attention buffers grow with the prompt: the Q·Kᵀ scores alone are 95 MB per core at 23k.

Use q4-w8a8 where RAM is tight.

**Before the fixes:**
- *Attention on the CPU in the default server.* The default server shares one KV cache across its slots, and upstream then builds attention over gathered K/V rows (`kv_rows`). The NPU declines that form, so every attention op fell back to the CPU, for Gemma too. llama now asks the accelerator first and keeps the dense-mask attention, which the NPU runs. The unified-cache census checks it: LFM3 0 → 57 attention ops on the NPU, Gemma 14 → 289.
- *Stale contexts.* `llama-bench` prefill past about 23k tokens aborted in the NPU attention-context allocation. The context cache kept stale long-KV shapes for 5 attention ops, a rule tuned to Gemma's global layers, which are 6 ops apart. LFM3's global layers are 1–2 ops apart, so 2–3 generations of 32k contexts stayed live next to the weights and filled the IOMMU domain. Allocation now frees every shape not used by the current op and retries. The flash-attention test replays that growth: n_kv from 512 to 32768 with sliding-window ops in between and 1.7 GB of weights resident.
- *IOMMU domain.* With NPU attention in the server, a ~25k prompt still aborted (`failed to allocate IOVA: -12`): the current op's attention buffers alone are 516 MiB, and they shared domain 0 with the packed weights and the weight matmul contexts. The attention contexts now use the first domain no weights use (`RKNPU_FA_DOMAIN` overrides it). Bench speed is unchanged. `server-long.sh` sends a 26k-token prompt through the default server: it fails with the old domain and passes now.

## Accuracy

The accuracy tasks are tokenizer-independent and log-likelihood scored. The task subsets are the same as in `README.md`. NPU rows use `LFM3_NPU_CFG`. The CPU rows use the QAD-Q4_0 files. The Gemma rows are from the earlier comparison.

| Task (items) | LFM3-1.7B NPU | LFM3-1.7B CPU | LFM3-VL NPU | LFM3-VL CPU | Gemma NPU | Gemma CPU |
|---|---|---|---|---|---|---|
| HellaSwag (400) | 53.50 | 52.8 | 36.25 | 36.3 | 63.3 | 68.0 |
| WinoGrande (500) | 58.2 | 61.6 | 51.4 | 49.2 | 59.6 | 70.0 |
| ARC-Challenge (299) | 26.1 | 26.8 | 27.4 | 28.4 | 38.5 | 50.2 |
| ARC-Easy (500) | 38.6 | 36.8 | 35.6 | 34.8 | 55.0 | 66.0 |
| MMLU (500) | 32.2 | 31.0 | 29.4 | 29.2 | 33.8 | 37.6 |
| TruthfulQA mc1 (500) | 24.8 | 24.0 | 25.0 | 25.4 | 26.4 | 30.2 |

These tasks score several sequences on one unified KV cache; the LFM3 columns ran with NPU attention (after the `kv_rows` fix). Every NPU entry is within about one standard error of the CPU (±2–2.6 points) except Winogrande: LFM3 −3.4 and LFM3-VL +2.2, both about 1–1.5 standard errors and in opposite directions.

Perplexity and KLD use one stream per sequence, never a unified cache, so the fix does not touch them.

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
| NPU, full size | **30/30** | 3.38 | 4.05 | 5.8 GiB |
| NPU, `--image-max-tokens 256` | **30/30** | **1.98** | 2.24 | 4.6 GiB |

The NPU runs are with NPU attention. Before the `kv_rows` fix, the capped run missed Titanic ("ship") and scored 29/30 at a 1.95 s median.
| CPU QAD-Q4_0, full size | 28/29 | 8.07 | 8.88 | 3.3 GB |
| CPU QAD-Q4_0, cap 256 | 28/29 | 6.29 | 6.39 | 2.9 GB |

## Agent tests

The raw output is `results/npu/results-npu.txt`.

| Test | NPU | CPU (QAD-Q4_0) |
|---|---|---|
| 7 tool-call commands, reasoning on | 6/7 (guard repeats 7/7, 6/7, 7/7) | 7/7 |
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
- **The vision tower,** unless `-mmdev RKNPU` is given.

## Open items

- **Memory:** Q8_0 on the NPU peaks at 4.5 GB for short prompts and 6.8 GB at 33k. Ways to reduce it:
  - Release the mmapped host pages of weights that are fully packed. This needs care, because the CPU decode path reads them.
  - Use q4-w8a8 as the low-memory configuration.
- **Short-context decode** is 22% slower than upstream (16.3 vs 21.0 t/s). Decode runs on the CPU in both builds, and the Q4_0 file decodes no faster on the NPU build (16.35 t/s). So the gap is in the NPU build's decode path, not the weights. Profile it with `RKNPU_PROFILE` next.
- **The vision tower is opt-in.** Auto-selecting ACCEL devices in mtmd would also select BLAS-type devices on other builds.
- **Not yet done:** LFM3-Audio and LFM3-Omni on the NPU, and NPU decode attention for head dim 128.
