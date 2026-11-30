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
