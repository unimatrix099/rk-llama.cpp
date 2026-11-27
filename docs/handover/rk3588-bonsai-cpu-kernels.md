# 3. Bonsai 2 27B on the RK3588 CPU

From notes (2026-08-31 to 2026-10-02). Repos: `unimatrix099/PrismML-llama.cpp` (standalone repo, not a network fork; default branch `prism`) and `unimatrix099/Bonsai-demo` (fork of `PrismML-Eng/Bonsai-demo`). Optimized branch: `opt/ptq1_0-arm-neon`. Side branches: `opt/ptq1_0-repack-gemv` (regression, not merged), `opt/pq2-opencl-mali` (blocked).

## Models tested (PrismML, need their llama.cpp fork; mainline loads them but outputs gibberish)

- Bonsai (v1) Ternary-27B `PQ2_0`, 1-bit 27B `Q1_0`, 8B variants of both. The v1 install was deleted from the board on 2026-10-02 for disk.
- Bonsai 2 27B `PTQ1_0` (1.75 bpw, 5.5 GiB) and `PQ2_0` (2.13 bpw, 6.7 GiB). Arch `qwen35` (dense, 26.9 B), reasoning on by default, Hadamard + sign-flip transforms. The Bonsai 2 repo is private (needs a HF token).
- Comparison models: ERNIE 4.5 21B-A3B Q4_0, LFM2.5-8B-A1B Q4_0.

## Baselines (llama-bench, `-ngl 0 -fa on -t 8`, performance governor)

| Model | size | pp t/s | tg t/s |
|---|---|---|---|
| Bonsai v1 27B PQ2_0 | 6.66 GiB | 1.41 | 1.13 |
| Bonsai v1 27B Q1_0 | 3.53 GiB | 5.40 | 1.87 |
| Bonsai v1 8B PQ2_0 / Q1_0 | 2.03 / 1.07 GiB | 5.05 / 19.2 | 3.64 / 6.41 |
| Bonsai 2 27B PQ2_0 (stock) | 6.70 GiB | 0.40 | 0.32 |
| Bonsai 2 27B PTQ1_0 (stock) | 5.53 GiB | 0.49 | 0.38 |
| ERNIE 4.5 21B-A3B Q4_0 | 11.64 GiB | 25.98 | 5.59 |
| LFM2.5-8B-A1B Q4_0 | 4.50 GiB | 63.26 | 7.96 |

MoE models are 15-25x faster at generation because only ~1-3B parameters are active. Sustained CPU read bandwidth is ~22-25 GB/s; the ternary models are compute-bound on unpacking, not bandwidth-bound.

## Optimization results

| Change | Result |
|---|---|
| NEON `ggml_vec_dot_ptq1_0_q8_0` (was scalar on ARM), bit-exact | PTQ1_0 tg 0.38 -> 0.67 (1.76x) |
| Fused unpack->dot | 0.70 |
| Threshold unpack (`q = -1 - (v>=86) - (v>=171)`, base-3 decode as two compares) | 0.80 |
| qh scalar tail vectorized | **0.86 t/s (2.26x)**, production |
| NEON `ggml_vec_dot_pq2_0_q8_K` (was scalar; hot path is q8_K, not q8_0) | PQ2_0 0.32 -> **1.35 t/s (4.2x)**, now the fastest Bonsai 2 band and higher precision |

PQ2_0 (1.35) now beats PTQ1_0 (0.86). This reverses the earlier "PTQ1_0 is the CPU pick" conclusion.

## NO-GO (measured, do not retry)

- Thread/affinity tuning (`-t 8` is best), native `-mcpu` flags, LTO, KV q8_0, flash-attn: no change.
- Software prefetch: no gain. The nrows=2 path is i8mm-only (the RK3588 has no i8mm).
- 4-row repack GEMV: the 1.24x single-core microbench became a regression at 8 threads (0.61 vs 0.70), and it doubles resident memory. Lesson: single-core cache-resident microbenchmarks do not predict threaded cold-weight decode.
- Speculative decoding: Bonsai 2 has no official drafter and the CPU is compute-bound.
- GPU decode: the Mali-G610 peak read bandwidth is 19.7 GB/s and a trivial int8 GEMV tops out at 0.84 t/s, below the CPU's 1.35. The OpenCL backend on Mali is blocked (work-group sizes are Intel-specific across ~60 sites). Vulkan via Panfrost exposes only llvmpipe.
- NPU: no rknn runtime on the board at the time; the op set does not fit LLM decode and 27 GB int8 will not fit in 16 GB.
- Heterogeneous CPU+GPU: ~1.1-1.2x ceiling, not worth building.
- Remaining headroom is ~9-19% per-op barrier spin (~400 ops/token), which needs graph fusion (high risk, ~4-5%).

## Method that worked

Profile first (`perf record`). The real hot function differed from the assumed one twice. Use a standalone harness on the board's A76 as a quick pre-filter, then confirm with the full llama-bench run. A full build on the board takes ~15-20 minutes. Use `-p 0` for tg-only runs, otherwise pp at ~0.5 t/s takes ~50 minutes. `llama-bench` prints only at the end. `llama-cli` is not a target in this fork (use `llama-completion`).

## How to continue

- Production kernels are in `ggml/src/ggml-cpu/arch/arm/quants.c` on `opt/ptq1_0-arm-neon`. Writeups: `docs/development/rk3588-ptq1_0-neon.md`, `rk3588-pq2_0-q8k-test.c`, `rk3588-ptq1_0-repack-gemv.md`, `opencl-mali-experiment.md`. Autoresearch artifacts: `autoresearch/loop*-*/`.
- No open work. If you resume, the only untried lever is graph-level op fusion to remove the barrier spin.
