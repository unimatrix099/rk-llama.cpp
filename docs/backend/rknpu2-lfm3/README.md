# LFM3 on the RKNPU2 backend: what was done, tests and benchmarks

The engineering record of branch `feat/lfm3-npu` (2026-11-30 to 2026-12-03): how the branch was built, every change it makes and why, the tests that guard it, and how to re-run the benchmarks.

The results themselves are in [`docs/research/lfm3-rk3588/npu.md`](../../research/lfm3-rk3588/npu.md), with raw files in `docs/research/lfm3-rk3588/results/npu/`. The CPU comparison these numbers are measured against is [`docs/research/lfm3-rk3588/README.md`](../../research/lfm3-rk3588/README.md). The plan the work followed is [`docs/superpowers/plans/2026-11-30-lfm3-npu.md`](../../superpowers/plans/2026-11-30-lfm3-npu.md).

## Outcome

LFM3-1.7B and LFM3-VL-2B run on the RK3588 NPU, compared with upstream llama.cpp on the CPU (QAD-Q4_0):

| | NPU (`LFM3_NPU_CFG`) | CPU |
|---|---|---|
| Prefill, 512 / 32k tokens | 347 / 163 t/s | 103 / 48 t/s |
| Decode at depth 0 / 32k | 16.3 / 5.9 t/s | **21.0** / 2.7 t/s |
| Default server, 13k-token prompt | 228 t/s prompt, 9.3 t/s generation | 71 / 7.2 t/s |
| Longest server prompt answered | 32 772 tokens | 24 939 tokens |
| HellaSwag / Winogrande | 53.50 / 58.2 | 52.8 / 61.6 |
| KLD vs Q8_0 CPU logits | 0.0308 | 0.125 |
| Image set (29 images + 1 text call) | 30/30, 3.38 s median | 28/29, 8.07 s |
| Peak RSS | 4.5 GB (short) to 6.8 GB (33k) | 2.7–3.0 GB |

**`LFM3_NPU_CFG`** is the chosen configuration: the Q8_0 GGUF files with `RKNPU_LMHEAD_W4=0`, so every matmul, the LM head included, runs W8A8. Add `-mmdev RKNPU` to put the LFM3-VL vision tower on the NPU. The d1-2B decision model runs its Q4_0 file with `RKNPU_HYBRID=W8A8_STANDARD`.

Gemma-4 E4B, the production model, did not regress. The branch is faster than production (`~/rk-llama.cpp-rebase`, `main` `bafaa6a40`):

| Gemma-4 E4B Q4_0 | production | branch |
|---|---|---|
| bench pp512 | 304.6 t/s | 486.5 t/s |
| bench tg32 | 9.9 t/s | 9.9 t/s |
| default server, 6.6k prompt | 182.1 t/s | 291.9 t/s |
| default server, decode | 5.32 t/s | 7.52 t/s |

## Hardware and conventions

- Orange Pi 5 Ultra (RK3588, 16 GB), clocks pinned.
  - The board's address comes from DHCP: `pi@192.168.0.178` until 2026-12-02, `pi@192.168.0.179` after a power outage. `guard-lfm3.sh` takes it from `RKNPU_BOARD`.
  - A reboot puts the CPU, NPU and memory clocks back on their ondemand governors. Re-pin them before benchmarking; the 2026-12-02 measurements were taken unpinned (about 4% slower prefill).
- Every run uses the A76 cores and 4 threads: `taskset -c 4-7 ... -t 4`, after `ulimit -n 65536`.
- One NPU process at a time.
- Board checkouts:
  - `~/rk-llama.cpp-lfm3`: this branch.
  - `~/rk-llama.cpp-rebase`: production; untouched by this work.
  - `~/llama.cpp-upstream`: upstream `db11654`, the CPU baseline.
- Models are in `~/models/lfm3/` and `~/models/`; test data is in `~/lfm3-tests/`, plus `~/wikitext-2-raw/` for perplexity.

## How the branch was built

1. **Replay.** The fork's commits were replayed onto upstream llama.cpp `db1165480`, the commit the CPU baseline was measured with. That commit brings LFM3, LFM3-VL, the `tools/mtmd` restructure and `/v1/systemone`. The branch therefore shares no history with `main` or `rknpu2`. Its first own commit is the plan (`50227fcc8`), and `073979ec4` is the replayed fork plus the earlier research docs.
2. **Conflicts resolved during the replay:**
   - Upstream added a `kv_rows` input (src[5]) to flash attention. The fork's CPU split-KV switch and its GQA-grouped kernel don't handle it, so both now also require that `kv_rows` is absent, and fall back to upstream's paths otherwise.
   - Upstream moved `seq_rm`'s loop into `llama_kv_cells::seq_rm`. The fork's rule that a tail removal moves the head to the first freed cell, which speculative (MTP) verification relies on to stay identical to normal decoding, is re-applied by a pre-scan.
3. **Gemma guard baseline.** On the new base the Gemma W4A4 32-chunk perplexity is 27.6076, not 27.41. The KLD against each base's own CPU reference is unchanged (0.6086 vs 0.6091), so the shift comes from upstream and is not a port defect. The guard takes `PPL_BASE` (27.6076 for this base).

## Changes, in order

Each entry gives the commit, what was wrong and the evidence for the fix.

| # | Commit | Change | Why, and evidence |
|---|---|---|---|
| 1 | `c4699b8` `1c3e649` | Tests take `RK_DIR` (board checkout) and `PPL_BASE` | Run the guards against the branch checkout without touching production |
| 2 | `4982c46` `a30235c` `c61a049` | Flash-attention test gets LFM3 shapes (head dim 128, 16 Q / 4 KV heads, SWA 256 masks in order and as a rotated ring). New `offload-census.sh` | A case now fails if the NPU declines the op. The census runs verbose: the accept lines are hidden otherwise |
| 3 | `b7329f4` | Only `output.weight` / `token_embd.weight` take the W4A4 re-scored LM-head path | `RKNPU_LMHEAD_W4` sent every Q8_0 weight to W4A4 (true for Gemma, whose only Q8_0 tensor is the head). LFM3 Q8_0 aborted: "one Q8_0 LM head expected" |
| 4 | `b5bb612` `dff3634` | `RKNPU_DEBUG_OPS` reports accepted non-matmul ops. LFM3 RoPE cases | LFM3 RoPE: head dim 128, NEOX, base 1e4 on SWA layers, 1e6 with `rope_freqs` on global layers. Bit-exact, 7/7 |
| 5 | `8066fd3` `1d6e02f` | The KV write (SET_ROWS) is taken when its source is a projection the backend runs | LFM3 writes V straight from its projection; Gemma's writes come from RoPE or a head norm. The CPU-side write split the graph and left attention on the CPU. Census FLASH_ATTN_EXT 0 → 55 |
| 6 | `03ea9c1` `2dc0cc9` | SwiGLU on the standalone GLU, the fused up/gate epilogues, the tiled gate/up path and the whole-FFN block | LFM3's FFN is SwiGLU; only GeGLU (Gemma) was supported. Bit-exact against ggml-cpu, 12/12 |
| 7 | `b84ce6e` `b9e45f7` | Suite stages select the build; quant-matrix stage. The LM head is registered by name | With `RKNPU_HYBRID=W8A8_STANDARD,W4A4_HADAMARD` every W4A4 Q8_0 weight registered as the head and aborted on the second |
| 8 | `5bfa4f4` | NPU attention declines `kv_rows` | Upstream attends through a row list when sequences share a unified cache; the NPU read rows 0..n_kv−1 anyway. HellaSwag 50.0 vs 53.0, with 45 answers flipped against the CPU (4 flip between two CPU runs). Plain perplexity never uses `kv_rows`, so KLD missed it. The flash-attention test gets a `kv_rows` case plus shared-prefix and odd-length cases (33) |
| 9 | `808946a` | llama keeps the dense-mask attention when an accelerator declines `kv_rows` | Fix 8 made every attention op of the default server (one unified cache across 4 slots) run on the CPU, for Gemma too. llama now asks each accelerator before choosing `kv_rows`. Unified-cache census: LFM3 0 → 57 attention ops on the NPU, Gemma 14 → 289. LFM3 server 6.5k prompt 184 → 254 t/s, decode 9.1 → 11.6 t/s |
| 10 | `3424710` | Quantization matrix; `LFM3_NPU_CFG` chosen | See *Quantization matrix* below |
| 11 | `6368a46` | mtmd uploads weights with `set_tensor` on host-visible accelerator buffers | The RKNPU buffer reports `is_host` (host and packed copies are both resident), so mtmd read mmproj weights straight into memory and the backend never packed them. With `-mmdev RKNPU` the first vision matmul aborted. New `vl-census.sh` |
| 12 | `3789e64` `d4c3a7d` | Image set and agent tests on the NPU build | Results in `npu.md` |
| 13 | `63f58df` | Attention-context eviction: on allocation failure, free every shape the current op does not use, then retry | The age rule (free after 5 unused ops) was tuned to Gemma's global layers, 6 ops apart. LFM3's are 1–2 apart, so 2–3 generations of long-KV contexts stayed alive and bench prefill aborted at ~23k. FA test `kv_growth_case`: n_kv 512 → 32768 with SWA ops between and 1.7 GB of weights resident (34 cases) |
| 14 | `6774302` | Full benchmark, `guard-lfm3.sh`, write-up | |
| 15 | `2e74a29` | Fused-FFN test (`test-rknpu2-ffn`) | The fused SwiGLU paths had no direct test. Mutation check: forcing GeGLU fails SWIGLU at M=512 (error 0.28) |
| 16 | `c318aec` | Attention contexts in their own IOMMU domain (`RKNPU_FA_DOMAIN` overrides); a failed allocation reports what each cache holds | With NPU attention in the server (fix 9), a ~25k prompt aborted: `failed to allocate IOVA: -12`. The current op's attention buffers alone were 516 MiB, in domain 0 with the packed weights and the weight matmul contexts. Speed unchanged. `server-long.sh` fails with `RKNPU_FA_DOMAIN=0` and passes now |
| 17 | `f5f6b2b` | Every unified-cache stage (server, multiple-choice tasks, images, agent tests) re-run with NPU attention | |

## Quantization matrix

Five configurations of LFM3-1.7B were measured. KLD is against the CPU Q8_0 logits (c512 × 4). HellaSwag uses 400 tasks and Winogrande 500, both with CPU attention (before fix 9).

| Config | Model | Env | KLD | HellaSwag | Winogrande | pp512 | tg32 |
|---|---|---|---|---|---|---|---|
| q8-w8a8 | Q8_0 | default (LM head W4A4 + rescore) | 0.0346 | 53.00 | 58.2 | 345.9 | 16.77 |
| **q8-w8a8-lm8** | Q8_0 | `RKNPU_LMHEAD_W4=0` | **0.0308** | 53.25 | 59.4 | 347.4 | 16.30 |
| q4-w4a4 | QAD-Q4_0 | default | 0.619 | 41.25 | 55.8 | 778.6 | 24.99 |
| q4-w8a8 | QAD-Q4_0 | `RKNPU_HYBRID=W8A8_STANDARD` | 0.126 | 50.75 | 60.4 | 345.9 | 16.35 |
| q8-hyb | Q8_0 | `RKNPU_HYBRID=W8A8_STANDARD,W4A4_HADAMARD` | 0.284 | 47.00 | 57.0 | 456.6 | 19.73 |

**How the configuration was chosen:**
- No configuration met the first rule, both scores within 2 points of the CPU.
- The fallback rule picks the lowest KLD: **q8-w8a8-lm8**, now `LFM3_NPU_CFG`.
- q4-w8a8 runs at the same speed with half the weight memory; it is the option where RAM is tight.
- q4-w4a4 is the speed option: 7.5× the CPU's prefill, at a cost of 11.5 HellaSwag points.

## Tests

All tests run on the board. Two guard scripts run them all and stop at the first failure.

### `docs/backend/rknpu2-lfm3/guard-lfm3.sh` (LFM3)

```
RK_DIR='~/rk-llama.cpp-lfm3' bash docs/backend/rknpu2-lfm3/guard-lfm3.sh      # from the repo root
```

| Check | What it proves | Result on `f5f6b2b` |
|---|---|---|
| Unit tests (`Makefile.rknpu2-tools`: check-dispatch, check, check-prep) | Host-side packing and dispatch logic | 0 failures |
| `offload-census.sh` + `expected-lfm3-1.7b.txt` | Every LFM3 weight class (attention, shortconv in/out, FFN, head) and the ops RMS_NORM, ROPE, SET_ROWS, FLASH_ATTN_EXT, GLU are accepted by the NPU | CENSUS PASS |
| Same census with `-kvu` | The same holds with a unified KV cache, as in the default server (fix 9) | CENSUS PASS |
| `vl-census.sh` | Every 2D mmproj weight is on the NPU with `-mmdev RKNPU`, and the image encodes | VL CENSUS PASS |
| KLD vs upstream CPU Q8_0 logits (c512 × 4, reference built on the fly) | Quality: KLD ≤ 0.0324, same top token ≥ 89.86% | 0.030847, 91.863% |
| `test-rknpu2-flash-attn.cpp` | NPU attention vs CPU: Gemma and LFM3 shapes, SWA masks and rings, `kv_rows` declined, shared-prefix masks, KV growth to 32k with weights resident | 34/34 |
| `test-rknpu2-rope.cpp` | RoPE bit-exact vs CPU (Gemma and LFM3) | 7/7 |
| `test-rknpu2-glu.cpp` | GeGLU and SwiGLU bit-exact vs CPU | 12/12 |
| `test-rknpu2-ffn.cpp` | Fused FFN block vs the unfused path (GeGLU, SwiGLU, M = 64 and 512) | 4/4 |
| `server-long.sh` | A ~26k-token needle prompt through the default `llama-server -c 40960` is answered (fix 16) | SERVER LONG PASS |
| `run_all.sh text`, 3 runs | 7 tool-call prompts through `llama-server`, each run ≥ 6/7 | 6/7, 7/7, 6/7 |

### `docs/backend/rknpu2-autoresearch/cpu-npu-2/guard.sh` (Gemma-4 E4B, production model)

```
RK_DIR='~/rk-llama.cpp-lfm3' PPL_BASE=27.6076 bash docs/backend/rknpu2-autoresearch/cpu-npu-2/guard.sh
```

Result on `f5f6b2b`:
- ppl32 27.6076 and KLD 0.604695, both identical to before this work;
- unified-cache attention census PASS (≥ 200 attention ops on the NPU, `expected-gemma4-e4b-fa.txt`);
- flash attention 34/34, RoPE 7/7, GLU 12/12, FFN 4/4;
- server decode identical to the reference, 4/4 in each of 3 runs.

### Running a single test

The kernel tests build against the board checkout:

```
cd ~/rk-llama.cpp-lfm3
g++ -O2 docs/backend/test-rknpu2-flash-attn.cpp -I ggml/include -Lbuild/bin -lggml -lggml-base -lggml-cpu -lggml-rknpu2 \
    -Wl,-rpath,$PWD/build/bin -o /tmp/test-rknpu2-flash-attn && /tmp/test-rknpu2-flash-attn
# the FFN test compares two runs:
RKNPU_FFN_BLOCK=0 RKNPU_FUSE_GLU=0 /tmp/test-rknpu2-ffn write /tmp/ffn-ref.bin && /tmp/test-rknpu2-ffn check /tmp/ffn-ref.bin
bash docs/backend/rknpu2-lfm3/offload-census.sh ~/models/lfm3/LFM3-1.7B-Q8_0.gguf docs/backend/rknpu2-lfm3/expected-lfm3-1.7b.txt [-kvu]
RKNPU_LMHEAD_W4=0 bash docs/backend/rknpu2-lfm3/server-long.sh ~/models/lfm3/LFM3-1.7B-Q8_0.gguf
```

**Census expectation files** list the weight classes and an `ops:` line. An entry `OP>=N` requires at least N accepted ops (Gemma's unified-cache attention: `FLASH_ATTN_EXT>=200`, because the broken build still accepted 14).

## Benchmarks

The benchmark scripts are in `docs/research/lfm3-rk3588/scripts/`. They default to the upstream CPU build. These variables point them at the NPU branch:

```
OUT=~/bench-logs/<dir> BIN=~/rk-llama.cpp-lfm3/build/bin LABEL=lfm-npu VLLABEL=vl-npu \
LFM=~/models/lfm3/LFM3-1.7B-Q8_0.gguf VL=~/models/lfm3/LFM3-VL-2B-Q8_0.gguf \
RUNENV=RKNPU_LMHEAD_W4=0 VLARGS="-mmdev RKNPU" STAGES="pp tg server ppl kld tasks-lfm tasks-vl images" \
bash docs/research/lfm3-rk3588/scripts/suite.sh
```

| Stage | What it measures | Result file in `results/npu/` |
|---|---|---|
| `pp` | `llama-bench` prefill at 128 to 32768 tokens | `lfm-npu-pp*.json` |
| `tg` | decode (tg32) at KV depth 0 to 32000 | `lfm-npu-tg-d*.json` |
| `server` | default `llama-server -c 40960`: needle and five-bullet summary at 1k to 40k-character prompts; `-np 2` parallel requests; `n_predict 0` | `server-lfm-npu.json`, `server-lfm-npu-np2.json` |
| `ppl`, `kld` | wikitext-2 perplexity (c512, c2048, c8192; VL c512); KLD vs CPU Q8_0 | `accuracy-final-lines-npu.txt` |
| `tasks-lfm`, `tasks-vl` | HellaSwag 400, Winogrande 500, ARC-C 299, ARC-E 500, MMLU 500, TruthfulQA mc1 500 (log-likelihood) | `accuracy-final-lines-npu.txt` |
| `images` | 29 images (OCR, counting, colour, charts, photos) plus a text-only tool call afterwards, full size and capped at 256 image tokens (`imgeval.py`) | `img-vl-npu-full.json`, `img-vl-npu-256.json` |
| `qm` | the quantization matrix above | `qm-*.txt` |

`run_all.sh text textnr vl d1` covers the agent tests:
- tool calls with reasoning on and off;
- four photo descriptions plus an image-to-tool-call;
- d1-2B decisions and routing.

Its output is `results/npu/results-npu.txt`. It takes `BIN`, `TEXTM`, `VLM`, `RUNENV` and `VLARGS` the same way.

**Timing on the board:** the last re-run of `server images tasks-lfm tasks-vl` plus `run_all.sh` took about 1.5 hours.

## What still runs on the CPU

- **Decode matmuls** (ubatches under 32 tokens): decode is memory-bound, and the CPU path skips the NPU round trip.
- **Shortconv convolutions:** 13 of the 24 layers; their projections run on the NPU.
- **The attention output gate:** too narrow for the NPU.
- **Decode attention:** the NPU's KV-mirror decode path exists only for head dim 512 (Gemma).
- **Prefill attention past 32 768 KV positions.**
- **The vision tower,** unless `-mmdev RKNPU` is given.

## 4-bit accuracy work (2026-12-01 to 2026-12-03)

The question: the NPU's 4-bit path (W4A4) is 2.2x faster at prefill than its 8-bit path but loses 11.5 HellaSwag points. Is that a mathematical limit or an implementation problem? The full study, with every table, is [`docs/research/lfm3-rk3588/w4a4-accuracy.md`](../../research/lfm3-rk3588/w4a4-accuracy.md); it opens with a section on how to read the KLD numbers.

**Answer:** about half each.
- **The activations** (int4, one scale per token) sit at the mathematical limit of a 16-level quantizer.
- **The weights** were re-rounded by the backend, which threw away the QAD training. GPTQ rounding, made offline, fixes much of that.

**What was added:**

| Piece | What it does |
|---|---|
| `RKNPU_W4_CODES=<dir>` | W4A4 weights take precomputed int4 codes and scales from `<dir>/<name>.w4`. Each file is checked against the tensor's shape, rotation, sign seed, K-segment size and an exact hash of the weights; a mismatch is ignored with a warning. |
| `ggml/src/ggml-rknpu2/rknpu2-w4-codes.h` | The `.w4` file format, shared by the backend and the tool. |
| `docs/backend/rknpu2-w4a4-sim/gptq-w4.cpp` | Writes a code set: `--rtn` (bit-identical to the backend's own rounding) or `--gptq` (calibrated on wikitext-2 train, about 29 minutes and 0.7 GB per model on the board). |
| `RKNPU_W8A8_NAMES=<substr>,...` | Mixed precision: the named weights run on W8A8_STANDARD, the rest keep their pipeline. |
| `RKNPU_W4A4_KSEG=<n>` | Research: one W4A4 scale per n values along K. Measured and rejected. |
| `docs/backend/rknpu2-w4a4-sim/` | The simulator, activation dumper, `test-gptq.cpp` (unit tests), `codes-check.sh` (KLD check of a code set), `paired-tasks.py` (paired McNemar comparison of two task logs). |

All three switches are off by default, and with them off the KLD is bit-identical to before (0.704371).

**Results** (LFM3-1.7B QAD-Q4_0; KLD against CPU Q8_0 logits, c512 x 8):

| Configuration | KLD | HellaSwag | pp512 / tg32 t/s |
|---|---|---|---|
| 4-bit, round to nearest | 0.704 | 41.57 (3000 tasks) | 743 / 23.7 |
| 4-bit + GPTQ | 0.440 | 44.70 (3000 tasks) | 764 / 24.0 |
| 4-bit + GPTQ, ffn_down on 8-bit | 0.322 | not measured | 418 / 21.3 |
| 8-bit compute on the same file | 0.160 | 50.75 (400 tasks) | 331 / 15.5 |

- GPTQ's HellaSwag gain is significant (paired, McNemar p = 7e-6). WinoGrande does not change (54.78 vs 54.62 on all 1267 tasks, p = 0.96).
- Finer activation scales cost more prefill than switching to 8-bit compute (512-value scales: 257 t/s for KLD 0.623).
- The remaining loss is the activations. The real fix would be training the model for the NPU's 4-bit format, which was not attempted.

**Tests:** `test-gptq` 6/6. The backend reproduces today's results exactly with RTN codes for LFM3 (KLD 0.704371) and Gemma-4 E4B (0.604695, 342 tensors). LFM3-1.7B's codes are rejected for LFM3-VL by the weights hash (142 rejections, PPL unchanged at 69.549). `guard-lfm3.sh` passes.

**Reproducing:** the commands are at the end of the study, under *Reproducing the GPTQ set*.

## Known limits and open items

- **Short-context decode** is 22% slower than upstream (16.3 vs 21.0 t/s). Decode runs on the CPU in both builds, and the Q4_0 file decodes no faster here, so the cause is in this build's decode path. The next step is to profile it with `RKNPU_PROFILE`.
- **Memory** is 4.5–6.8 GB with Q8_0:
  - the file mapping and the packed copy are both resident;
  - the attention buffers grow with the prompt.
- **Winogrande** is 3.4 points under the CPU with NPU attention (about 1.5 standard errors).
- **The vision tower is opt-in** (`-mmdev RKNPU`). Auto-selecting accelerators in mtmd would also select BLAS devices on other builds.
- **Deferred minor test gaps:**
  - after the attention-cache eviction, the sliding-window shape is rebuilt on the next op (a little speed near 32k);
  - `offload-census.sh` passes when the gguf Python module fails to import;
  - the `-np 2` summary check is weak;
  - the Q6_K tied LM head is tested only indirectly;
  - `kv_growth_case` checks NPU acceptance only on its last step.
- **Not done:** LFM3-Audio, LFM3-Omni, and NPU decode attention for head dim 128.
