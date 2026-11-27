---
name: rk3588-rebase-mtp
description: "Fork rebased onto upstream 2026-10-02 (branch rebase/w4a4-on-upstream); Gemma-4 MTP drafters measured, best decode E4B 10.67 / E2B 19.94 t/s; next opportunity = repacked routed copy"
metadata:
  node_type: memory
  type: project
  originSessionId: 07117338-6dde-411f-94d9-7e827590afe8
  modified: 2026-10-02T22:49:04.349Z
---

On 2026-10-02 the RKNPU2 fork was rebased onto ggml-org master (4ebdf2c74) as local branch `rebase/w4a4-on-upstream` (not pushed). The feature branch `feat/w4a4-neon-prep` has a parentless root commit (cb909e64f = copy of rknpu2 tip 81eff6a45), so the rebase is two-stage: rknpu2's 12 commits onto upstream, then the feature commits onto that. Fork base was upstream 650bf14eb. The fork's Gemma-4 QAT workaround commit was dropped (upstream supersedes it).

Validated with a paired A/B on the board: bit-identical PPL (26.8771), speed equal or better. Gemma-4 MTP results, all output-identical: pure CPU with `--spec-draft-n-max 3` is best (E4B 10.67, E2B 19.94 t/s), because the M=4 verify batch fits the CPU_REPACK 4-row tile. Routed mode loses with MTP because its CPU path reads the plain (not repacked) RKNPU host copy. The backend now implements `ggml_backend_set_n_threads`, which fixed libgomp churn on M>1 verify batches (NPU MTP 5.26→8.49).

**Why:** this is the new baseline. Older docs' E4B numbers came from ggml-org's E4B Q4_0, not unsloth's (the guide is now fixed). The board also changed after the 2026-09-24 reflash: pure-CPU decode is now faster than routed.

**How to apply:** build on the rebased branch. The top open opportunity is a routed mode whose CPU copy is repacked, combining NPU prefill with repacked decode and MTP. Details are in decode research #1b. See [[rk3588-board-access]] and [[rk3588-project-workflow]].

**Update 2026-10-05 (NPU decode loop):** on `rebase/w4a4-on-upstream`, E4B pure-NPU W4A4 decode went from 5.81 to 8.24 t/s (+42%), bit-identical. The biggest single gain was running NPU segments on ggml's hot OpenMP team (+28.7%). The NPU share of each token is now at the board's ~26.6 GB/s bandwidth ceiling. A pre-existing llama-server segfault (zero-row output mul_mat → 713 MB packed read-back) was fixed in 52647f68e. Write-up is decode research #1c; the loop harness is in `docs/backend/rknpu2-autoresearch/`. The board is now at **192.168.0.178** (the IP changed).

**Update 2026-10-05 (prefill loop):** E4B pp512 went from 68.4 to 161.5 t/s (2.36×), pp128 to 150.4, and decode tg64 to 8.63, on `rebase/w4a4-on-upstream`. The NPU now also runs prefill flash attention and the BF16 per_layer_model_proj, and prefill is pipelined. Driver gotcha: the RKNN driver converts a non-native runtime B matrix at `rknn_matmul_set_io_mem` time, so you must re-bind after writing it. W4A4 output is chaotic and 8-chunk perplexity is useless as a gate; use 32-chunk PPL plus KLD vs the CPU logits (`~/kld-cpu-e4b-4ch.bin` on the board). The remaining prefill limit is the CPU dequant of the NPU's INT16 output (~31%). Details are in decode research #1d/#1e.

**Update 2026-10-05 (prefill loop 3, CPU-side work):** E4B pp512 went from 161.5 to 203.4 (pp128 169.7, tg64 8.65), and all keeps were bit-identical. The gains came from GEGLU in the backend fused into up's dequant, deferring the FFN gate's dequant into that fused GEGLU (`RKNPU_DEFER_GATE`), host buffer types, ZVA stores, and K-segment-local Hadamard. Lessons:
- Pin code alignment with `-falign-*=64` and judge small effects with a same-binary env A/B. Rebuilt binaries swing ±5%.
- Dequant at N=10240 is ~3.5× slower per element than at N≤2560, so cutting bytes wins and re-blocking does not.
- `perf record -e cycles:u -D 12000` works without sudo on the board.

Details are in decode research #1f.

**Update 2026-10-06 (prefill loop 4, whole-block scheduling):** E4B pp512 went from 208 to 275 (pp128 188.7, tg64 8.78, NPU+MTP n=1 9.29), stopping at iteration 30/40 on a plateau.
- The FFN `[gate, up, GLU, down]` and the NPU attention now run as scheduled blocks across nodes.
- ggml-cpu fuses norm+mul+add(+scale)(+next norm).
- Lesson: GCC contracts `vmulq`+`vaddq` intrinsics into an FMA. Fused float ops need an `asm("" : "+w"(p))` barrier to stay bit-identical.
- Open issue: NPU attention output depends on which core serves a KV group (±0.02% PPL).
- Q/K/V sharing a sign vector per layer costs +9.7% PPL.
- The container's cmake lived in the scratchpad and is gone, so build on the board (`verify.sh`). `pkill -f pattern` can kill its own shell.

Details are in decode research #1g.

**Update 2026-10-06 (attention block, steps 1-3):** Q/K/V head norms, RoPE and the KV-cache writes are now fused into the projection dequant, and all of it is bit-identical. pp512 went from ~277 to ~288, and pp128 to 192.
- Trap: llama pins tensors named "norm" to the CPU, so gemma4.cpp builds the Q/K norms without that name.
- RoPE exactness depends on GCC's FMA contraction; `test-rknpu2-rope.cpp` checks it in the guard.
- Step 4 (block-causal scheduler) was stopped at the probe. Attention is CPU-bound and only ~55 ms of NPU time is exposed, so the ceiling is ~2-3%.
- Open options, already discussed with the user: (1) a small cross-node overlap, (2) FP16 softmax, (3) W8A8 attention projections. They are in decode research #1h.

The board was shut down on 2026-10-06 at the user's request and must be powered on again before any board work.

**2026-10-07:** the move to the new machine worked: baseline pp512 288.8, guard bit-identical. Then #1h step 5, `RKNPU_FA_RANGE`, which makes the softmax gather and mask scan range-limited: +1.7% A/B (291.9 vs 287.1), bit-identical. It is UNCOMMITTED in the working tree and applied on the board as a diff. A fused P normalize+convert was discarded (noise). Next candidate: split attention items into head halves to shrink the head QK and tail PV waits (19.6 + 31.5 ms per pp512).
Committed later on 2026-10-07 as 11280aa4e (code) and 9f78ed7af (docs); not pushed. Step 6, head-half split (`RKNPU_FA_SPLIT`), was a NO-GO: -0.35%. The waits fell by 34 ms, but softmax and fill slowed by ~40 ms under more NPU overlap (DRAM contention), so the code was reverted. **Lesson:** hiding NPU waits is not free here, because memory-heavy CPU stages slow down when overlapped. Prefer cutting CPU work or memory traffic.

**2026-10-07 MTP (§1i):** MTP decode went from 11.86 to **17.85 t/s** (pinned server, n_max 5, p_min 0.6). It needed two changes:
- `RKNPU_W8A8_NATIVE`: the Q8_0 LM head on W8A8 had NORM A/C, so the runtime converted C on one thread, and the M=4 verify cost 85 ms instead of 21 ms.
- The centroid drafter: converter plus graph, and the drafter must be reconverted to `~/models/gemma-4-E4B-it-assistant-centroid-F16.gguf`.

Results:
- The guard is bit-identical.
- The holdout was 4/6 identical at 256 tokens, because decode logits depend very slightly on the batch size (KLD 2e-6). This predates the change.
- The server must be pinned with `taskset -c 4-7`; the bench script did not pin it.

Status: uncommitted when written. Plain tg64 is unchanged at 8.78; the remaining exact levers are under 5%.
**Update (later on 2026-10-07):** committed as 1f89bbef0, 8782f7c38 and 50ec1f167; not pushed.
- Best exact setup: 18.19 t/s, from `RKNPU_EXCLUDE_TYPES=f16` (drafter on CPU) plus n_max 5 and p_min 0.6.
- Target decode on the NPU is batch-invariant; the `batchdiff.cpp` harness proves it.
- The holdout divergence (4/6) comes from the MTP serving flow; the CPU path diverges too. It is open.
- KLD of 2e-6 in llama-perplexity is a measurement floor, not a real difference.
- A W4A4 LM head gives +11% tg64 but -7% MTP; not adopted.
- Gotcha: `-dev none` does not disable RKNPU (it registers as an ACCEL device). Use `RKNPU_CPU_DECODE=999999` for CPU-only.

**2026-10-07, §1j:** the MTP divergence was ggml-cpu split-KV flash attention (upstream PR #19209). For 1-row decode with nek1 >= 512, i.e. position >= 256, it splits the KV range; batches don't, and its FP16 VKQ accumulation then rounds differently.
- Fix: off by default (`GGML_CPU_FA_SPLIT_KV=1` restores it). The holdout is 6/6 at both 256 and 512 tokens, with no speed cost.
- The bisect tools (replay.cpp, posdiff.cpp) are in `docs/handover/profiling-patches`.
- Not reported upstream; that's the user's call (AGENTS.md: no AI-written issues or PRs).

**2026-10-08, end of session:** pushed through `9bb95f17f` to the fork.
- §1k: GGML_CPU_FA_GROUPED, a GQA-grouped CPU flash attention for small batches. It is byte-identical; the 6-row verify at depth 768 went 194 -> 162 ms; MTP is 13.48 t/s at 512 tokens and 18.37 t/s on the bench prompts.
- Pending: re-run the 6-prompt MTP holdout (`docs/handover/profiling-patches/mtp-holdout.sh`; copy it to the board's /tmp). The run was cut off by the shutdown.
- Next idea: the remaining CPU attention cost at depth (M=1 still +11 ms at d768), and decode at long context in general.
- Push from this machine with `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push origin rebase/w4a4-on-upstream`. `~/.gitconfig` is read-only. gh is logged in as unimatrix099, which may not survive a container recreate.
- The user acknowledged the AGENTS.md push rule for their fork only (2026-10-07). Never push to upstream.

**2026-10-09, production wrap-up:**
- Built `main`: the 12 original backend commits, then 5 generic topics (bf16, geglu, fusion, FA, centroid), then rknpu2, tools and docs. It is code-identical to `rebase/w4a4-on-upstream` (ecb4faa73) except for ASCII comment fixes.
- The 5 generic commits cherry-pick and build on plain upstream 4ebdf2c74. A local branch `upstream-topics-check` holds them.
- Production tests found and fixed three crashes (§1l): the attention context-cache leak (prompts of 8k+), librknnrt aborts above 16k (NPU attention is capped at 16384), and an async-runner race (server segfault).
- Guide: `docs/backend/RKNPU2-production.md`.
- Limits: 32k context works. pp 296@512, 113@16k, 28@32k. tg 8.97 -> 4.27 at 32k depth. MTP 18.4 t/s on short prompts.
- Long-prompt output depends slightly on server history (KV layout); a fresh server is deterministic.
- Original repo: invisiofficial/rk-llama.cpp has diverged (rebased 10-07, own per-channel quantization), so PRs there need ports.
- Pushed to the fork on 2026-10-09 with the user's ack: main 4fd152cdb, rebase ecb4faa73.

**2026-10-09 evening, long-prompt loop (§1m), cut off by the usage limit:** committed f20949be0 (P*V K-chunks of 2048 + age-5 context eviction) and the docs; NOT pushed. Verified: pp16384 160.3 (was 113), pp32768 104.7 (was 28; needs RKNPU_FA_MAX_KV=32768, default still 16384). FP16 scores (+10% at 8k, passes the tolerant gate) and a NEON V transpose (no gain) are parked in autoresearch/loop-pp-long/pending-s16-vt.diff: with S16 on, 16k/32k fail at PV chunk context creation; cause unknown. Board build = f20949be0. Remaining: raise FA_MAX_KV default after the full suite, run the full guard/production tests, decide on S16.

**2026-10-09 night, long-prompt loop done (§1m):** 6 keeps committed on rebase/w4a4-on-upstream (through the short-ubatch fix + MAX_KV default 32768), NOT pushed, main not rebuilt. pp8k 166->~220, pp16k 113->~181, pp32k 28->~134. Server: 12.8k prompt 165-169 t/s, 24.8k 139 t/s, needle ok. Discards: PV over 3 cores, NEON V transpose, direct FP16 softmax reads, chunked QK. Still to do: full production suite on the final build, update production tables, rebuild main (split_topics.py in scratch is gone; redo from the commit list), push with ack.

**2026-10-10, full suite + §1n:** suite on bf1700729 clean (needle 10/10, MTP==no-draft 10/10, server peak RSS 10.1 GiB at 24.8k, PPL 2k 22.64 / 8k 21.89). RKNPU_FA_ONLINE_MIN=4096 (+3-6% pp<=4k) broke MTP identity on the 12.8k summary (verify batches themselves bit-exact, longdiff.cpp) -> default 0, 4096 opt-in. Rebuilt local `main` (463ef44f8; long-prompt code folded into the rknpu2 commit, comments ASCII-cleaned) and rebase branch 1c404f28c; board on main tip build (pp512 292.6, tg 8.94). NOT pushed: main needs a force-push to the fork, needs user ack. Open: why the mixed threshold moves the MTP server's decode.

**2026-10-10 later, §1n root cause:** MTP!=no-draft was NOT the softmax threshold: llama_kv_cache::seq_rm set head to the lowest freed cell; in the full SWA ring (2560 cells) rejected drafts then shifted the cell order -> CPU FA rounding differs -> flips at near-ties (any setting). Fix e649facc6 (head = cell of first removed position, tail removals); 10/10 identical with MIN 4096 and 0. Default RKNPU_FA_ONLINE_MIN back to 4096 (pp512 301). Guard passed. Local main d73e89936 (kv fix = own generic commit, upstream PR candidate), rebase 428eb383f; NOT pushed yet (main force-push needs ack). Debug tools: longdiff.cpp, longrej.cpp; LOGITDBG/KVDBG prints were temporary. Gotcha: `pgrep -f prodtest.sh` inside ssh matches its own bash -c (use ^bash anchor).

**2026-10-10 §1o probe GO (commit 0719a6579, not pushed):** NPU decode/verify attention with persistent native-layout KV mirror: per global layer at 32k decode 7.2 ms vs CPU ~18.4, verify(6) 11.1 vs ~57; NPU rows bit-identical M=4 vs 24. Appends: whole rknn_mem_sync 0.85 ms; from_fd view sync does NOT flush; non-cacheable mem2 NOT coherent; dc cvac on touched lines + dsb works (1.7 us). Projection decode 32k 4.1->~6.1 t/s, verify 2.5x. Pushed main d73e89936 / rebase 428eb383f earlier same day.

**2026-10-10 night, §1o implementation WIP (branch wip/npu-decode-attn b7d475c28, pushed to fork as a separate branch; rebase/w4a4-on-upstream + main untouched):** RKNPU_FA_DEC decode/verify attention over a global KV mirror works (RKNPU_FA_DEC_CHECK=1 passes): tg32 d16k 5.63->6.59, d32k 4.31->5.55, d0 8.98->8.60. Gotchas found: llama auto-FA probe disabled FA model-wide when RKNPU took 1-token FA (fixed in llama-context.cpp); mirror must update inside rknpu_kv_store_row (deferred decode collects); llama-bench clears KV between reps -> spot-check refill. NEXT: MTP identity (ident.sh, server stage), quality, P*V speed (17 runs/head at 32k), teardown "failed to destroy handle", then suite + fold into main. Full TODO in decode research §1o "implementation status". Board at shutdown = wip build (DEC on): rebuild main d73e89936 before production.

**2026-10-11 §1o DONE (pushed 2026-10-11):** NPU decode attention kept, default on (RKNPU_FA_DEC=1, RKNPU_FA_DEC_CPU_MAX=1024 per-row CPU kernel, P*V over 3 cores). MTP==no-draft 10/10 + holdout 6/6, guard pass, tg32 median 16k 5.72->6.87, 32k 4.43->5.98, MTP 24.8k summary 5.42->8.51; short ctx unchanged. Local main 76a0e627f (new generic commit llama-context), rebase/w4a4-on-upstream a7f50b60f (ff of wip/npu-decode-attn). Board runs main 76a0e627f. Push needs ack (main force-push). Cosmetic "failed to destroy handle" at context free. Board sudo: echo pw | sudo -S -p "" bash ~/rk3588-scripts/fix_freq_rk3588.sh.

**2026-10-11 evening, §1p loop (6 ideas):** only INT8 K (RKNPU_FA_DEC_K8, default on) kept: tg32 @16k 6.96, @32k 6.30. NO-GO: prefill from mirror (repack 6.9 of 123 s, overlapped), drafter overlap/Q8 drafter, n_max/p_min sweep (keep 5/0.6), SWA on NPU, background ctx creation. Biggest remaining long-prompt cost: prefill CPU softmax (54 s of pp32768). Pushed 2026-10-11: main a80f08cc0, rebase 408033f3a. Board runs main a80f08cc0.

**2026-10-12 §1q prefill softmax: all NO-GO** (finer pipelining RKNPU_FA_SPLIT slower — K re-read; fused gather slower — strided; A55 helpers no gain — bandwidth). Probe: pp32k global FA wall 89.5 s = CPU 62.3 (softmax 54.4) + head/tail idle 27 s. Core assignment changes PPL (26.5468 vs 26.527): #1g confirmed. Experiments reverted; docs commit 9b6785fa7 on rebase branch, NOT pushed. Board back on main a80f08cc0 build. Board sudo: echo pw | sudo -S -p "" bash ~/rk3588-scripts/fix_freq_rk3588.sh.

**2026-10-12 §1r tg loop (4 ideas):** KEPT #1 LM head W4A4 + exact re-scoring (RKNPU_LMHEAD_W4 default on, margin 14; Q8_0 bytes kept host-side; max INT4 logit error 5.7): tg64 8.96->9.8, holdout MTP 17.52->18.78, PPL32 27.00 (was 26.55, in gate), MTP identity kept. NO-GO by probe: #2 QKV/gate-up fusion (2.2%), #3 PLE proj on NPU (1.4%), #4 draft trees (+4.9% tokens vs +12% rows). Open: verify row costs ~11 ms at depth 4k (SWA CPU attention walks the 2560 ring) -> mask-range skip idea. Final checks passed 2026-10-12 (server 10/10 ident, holdout 6/6, PPL32 26.92); docs commit 9b470f68d on rebase; pushed 2026-10-12: main d5ac39969, rebase 9b470f68d. Scratchpad dir can vanish mid-session: keep probe scripts in the repo or on the board.

**2026-10-12 evening, §1s verify cost:** measured in the server: verify row costs 12-15 ms at any context (LM head 3.4, NPU-attn per-row softmax 2.5, prep/dequant 2.6, CPU SWA attn + ops 2-3, scheduler 2) — no single lever; draft trees stay NO-GO. Fixed: LM head re-scoring two-stage + SDOT (flat positions had 10k+ candidates: 9 -> 3.4 ms/row; harness M=6 all-logits 207 -> 177 ms); mirror fill [0,n_kv) only (first batch after 12.8k prompt 2.2 -> 1.4 s). Pitfall: an incremental per-token fill re-synced the whole mirror every token (-1.5% MTP) — reverted. Board-side temp patches must be reverted with `git checkout -- .` before verify.sh (checkout fails otherwise). Pushed 2026-10-12: rebase eef97a889, main 0f29eb678.

**2026-10-12 night, §1t loop (5 ideas): all NO-GO.** K limit 10240: tg +1.5% but prefill garbage (PPL 1e9) — reverted; n-gram+MTP hybrid: no gain, 3/16 outputs differ; drafter attn on NPU / shared signs / lazy re-scoring: below bar by bound. Pushed 2026-10-12: rebase 6a38c763e, main 39d498504 (docs only; code = 0f29eb678). Board rebuilt on main 0f29eb678. Conclusion: generation levers exhausted (9.8 plain / 18.8 MTP short / 9.7 MTP 24.8k).
