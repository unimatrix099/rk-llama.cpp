# LFM3 on the RK3588 NPU

Branch `feat/lfm3-npu` (upstream db1165480 plus the RKNPU2 fork). Orange Pi 5 Ultra, clocks pinned,
`taskset -c 4-7 -t 4`. Raw results: `results/npu/`.

## Quantization matrix (LFM3-1.7B, Task 5)

KLD and same-top are against the CPU Q8_0 reference (c512, 4 chunks). HellaSwag uses 400 tasks and Winogrande 500 tasks,
both at `-c 2048 -np 16`. The ±1 standard error is about 2.5 points for HellaSwag and 2.2 for Winogrande.

| cfg | model | env | KLD | same top | HellaSwag | Winogrande | pp512 | tg32 |
|---|---|---|---|---|---|---|---|---|
| q8-w8a8 | Q8_0 | default (LM head W4A4 + rescore) | 0.0346 | 92.0% | 53.00 | 58.2 | 345.9 | 16.77 |
| **q8-w8a8-lm8** | Q8_0 | `RKNPU_LMHEAD_W4=0` | **0.0308** | 91.9% | 53.25 | 59.4 | 347.4 | 16.30 |
| q4-w4a4 | QAD-Q4_0 | default | 0.619 | 65.7% | 41.25 | 55.8 | 778.6 | 24.99 |
| q4-w8a8 | QAD-Q4_0 | `RKNPU_HYBRID=W8A8_STANDARD` | 0.126 | 83.8% | 50.75 | 60.4 | 345.9 | 16.35 |
| q8-hyb | Q8_0 | `RKNPU_HYBRID=W8A8_STANDARD,W4A4_HADAMARD` | 0.284 | 76.4% | 47.00 | 57.0 | 456.6 | 19.73 |
| *CPU baseline* | QAD-Q4_0 | upstream CPU | 0.125 | 84.1% | 52.8 | 61.6 | 103.2 | 21.0 |

## Decision: `LFM3_NPU_CFG` = Q8_0 + `RKNPU_LMHEAD_W4=0`

Rule 1 required HellaSwag and Winogrande within 2.0 points of the CPU QAD-Q4_0 baseline. **No configuration passes.** Two
come close:

- **q8-w8a8-lm8** misses on Winogrande by 0.2 points (−2.2).
- **q4-w8a8** misses on HellaSwag by 0.05 points (−2.05).

Rule 3 therefore applies: the lowest KLD wins, which is **q8-w8a8-lm8**.

**Accuracy cost against the CPU QAD-Q4_0 baseline:**

- HellaSwag: +0.45.
- Winogrande: −2.2. That is one standard error, so it is not distinguishable from noise at 500 tasks.
- KLD to the full-precision-equivalent CPU Q8_0 reference is 4× *lower* than the CPU Q4 model's.

**Speed:**

- Prefill is 3.4× faster (pp512 347 vs 103 t/s).
- Decode is 22% slower (16.3 vs 21.0 t/s). Decode MUL_MATs run on the CPU, and Q8_0 weights are twice the bytes of Q4_0.

**Notes on the other configurations:**

- **q4-w4a4** is the speed option: pp512 is 7.5× the CPU and decode is faster than the CPU. It costs 11.5 HellaSwag points. W4A4 activation quantization on top of the QAD weights does not hold up for this model.
- **q8-hyb** sits in between on both speed and accuracy, and passes neither rule.

## LFM3-VL-2B on the NPU (Task 6)

**Configuration:**
- Q8_0 language model with `RKNPU_LMHEAD_W4=0`.
- Q8_0 mmproj on the NPU with `-mmdev RKNPU`.

With that flag, all 84 vision-tower matmul weights (14 blocks, plus `mm.0` and `mm.2`) run on the NPU. That needed a fix in mtmd: it read weights straight into host-visible buffers, so the NPU never packed them. See `docs/backend/rknpu2-lfm3/vl-census.sh`. The tower encodes one 1200-patch image in 2.48 s on the NPU, against 4.66 s on the CPU.

Without `-mmdev`, mtmd only auto-selects GPU devices, so the vision tower stays on the CPU.

There are 29 images, plus one text-only tool call sent after them (`text-after-image`):

| run | score | median s/image | mean | peak RSS |
|---|---|---|---|---|
| NPU, full resolution | **30/30** | 3.45 | 4.13 | 5.8 GiB |
| NPU, `--image-max-tokens 256` | 29/30 (misses Titanic: "ship") | 1.95 | 2.14 | 4.6 GiB |
| CPU QAD-Q4_0, full (earlier run) | 28/29 | 8.07 | — | — |
| CPU QAD-Q4_0, 256 (earlier run) | 28/29 | 6.29 | — | — |

## Agent tests and server robustness (Task 7)

The raw outputs are `results/npu/results-npu.txt` and `results/npu/server-lfm-npu*.json`.

**Configuration:**
- `LFM3_NPU_CFG`.
- For the VL and d1 runs, the vision tower is on the NPU (`-mmdev RKNPU`).
- d1 (Q4_0 only) runs with `RKNPU_HYBRID=W8A8_STANDARD`.

**Agent tests:**

| Test | Result |
|---|---|
| Tool calls, reasoning on | 6/7 |
| Tool calls, reasoning off | 7/7 |
| VL vision + tool call | PASS |
| d1 routing | 4/4 (pizza `food 0.99`, wall `landscape`) |

The reasoning-on miss is "Dim the bedroom light to thirty percent". The model reasons past `max_tokens 200` and never calls the tool. The CPU fails the same item with the same Q8_0 file, and one NPU repeat scored 7/7.

**Long prompts (needle and summary), `-c 40960`:**

| prompt tokens | needle | pp t/s | tg t/s |
|---|---|---|---|
| 824 | ok | 200 | 14.6 |
| 3 322 | ok | 232 | 11.5 |
| 6 516 | ok | 189 | 9.2 |
| 13 005 | ok | 134 | 6.6 |
| 24 939 | ok | 87 | 4.3 |
| 32 772 | ok | 71 | 3.5 |

The 32 772-token prompt is past the 32 768 limit of NPU attention, so its global layers fall back to CPU attention. The answers are still correct.

**Other server checks:**
- With two slots (`-np 2`), the 4k needle and summary run in parallel and both answer correctly.
- A `n_predict 0` request returns without error.

**Peak RSS** is 4.5 GB at short prompts and 5.0 GB at 33k tokens. It counts:
- the mmapped Q8_0 file (1.7 GB, file-backed);
- the NPU's packed weight copy;
- the KV cache.

The QAD-Q4_0 file roughly halves the first two.
