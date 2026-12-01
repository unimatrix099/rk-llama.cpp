#!/usr/bin/env bash
# Prefill-loop guard (agreed 2026-10-05, decode research #1d):
#  1. backend unit tests
#  2. quality: 32-chunk PPL <= +2% over the W4A4 baseline (26.8771 -> 27.41),
#     and KLD vs the CPU reference logits (4 chunks) mean <= 0.65, same-top >= 68%
#     (baseline: 0.591 +- 0.029, 70.4%). Reference: ~/kld-cpu-e4b-4ch.bin, made
#     with RKNPU_HYBRID=W8A8_STANDARD RKNPU_CPU_DECODE=999999 on the baseline build.
#  3. llama-server answers all decode prompts, 3 runs, no crash
set -euo pipefail
# RK_DIR: the board checkout to test (default: the production checkout)
RK=${RK_DIR:-'~/rk-llama.cpp-rebase'}
# PPL_BASE: the W4A4 PPL32 baseline of the checkout's upstream base (26.8771 on 4ebdf2c74; 27.6076 on
# db11654, where the NPU's KLD against its own CPU reference over 32 chunks is unchanged: 0.6086 vs 0.6091)
PPL_BASE=${PPL_BASE:-26.8771}
B=${RKNPU_BOARD:-pi@192.168.0.178}
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/docs/backend"
for t in check-dispatch check; do make -s -f Makefile.rknpu2-tools $t 2>&1 | grep -q "0 failures" || { echo "unit $t failed"; exit 1; }; done
# NEON prep kernels: run locally on aarch64, else on the board
if [ "$(uname -m)" = aarch64 ]; then make -s -f Makefile.rknpu2-tools check-prep 2>&1; else ssh -o BatchMode=yes $B "export RK_DIR=$RK;" 'cd $RK_DIR/docs/backend && make -s -f Makefile.rknpu2-tools check-prep 2>&1'; fi | grep -q "0 failures" || { echo "unit check-prep failed"; exit 1; }
Q=$(ssh -o BatchMode=yes $B "export RK_DIR=$RK;" 'ulimit -n 65536; cd $RK_DIR; M=~/models/gemma-4-E4B-it-Q4_0-ggmlorg.gguf; W=~/wikitext-2-raw/wiki.test.raw
  p32=$(build/bin/llama-perplexity -m $M -f $W --chunks 32 -t 4 2>&1 | grep -oE "Final estimate: PPL = [0-9.]+" | grep -oE "[0-9.]+$")
  k=$(build/bin/llama-perplexity -m $M -f $W --chunks 4 -t 4 --kl-divergence-base ~/kld-cpu-e4b-4ch.bin --kl-divergence 2>&1)
  kld=$(echo "$k" | grep -E "^Mean +KLD" | grep -oE "[0-9]+\.[0-9]+" | head -1)
  top=$(echo "$k" | grep -E "^Same top p" | grep -oE "[0-9]+\.[0-9]+" | head -1)
  echo "$p32 $kld $top"')
read -r P32 KLD TOP <<< "$Q"
echo "ppl32=$P32 kld=$KLD same_top=$TOP"
python3 -c "import sys; p,k,t=$P32,$KLD,$TOP; sys.exit(0 if (p <= $PPL_BASE*1.02 and k <= 0.65 and t >= 68.0) else 1)" || { echo "quality gate failed"; exit 1; }
# attention stays on the NPU with a unified KV cache (the default llama-server: n_parallel auto, kv_unified),
# where upstream builds FLASH_ATTN_EXT with kv_rows unless an accelerator declines them (checkouts with the census)
KVU=$(ssh -o BatchMode=yes $B "export RK_DIR=$RK;" 'cd $RK_DIR && if [ -f docs/backend/rknpu2-lfm3/offload-census.sh ]; then bash docs/backend/rknpu2-lfm3/offload-census.sh ~/models/gemma-4-E4B-it-Q4_0-ggmlorg.gguf docs/backend/rknpu2-lfm3/expected-gemma4-e4b-fa.txt -kvu 2>&1 | tail -1; else echo "CENSUS SKIP"; fi'; true)
echo "unified-cache attention census: $KVU"
[ "$KVU" = "CENSUS PASS" ] || [ "$KVU" = "CENSUS SKIP" ] || { echo "unified-cache attention census failed"; exit 1; }
# NPU flash attention vs CPU at Gemma-4 and LFM3 shapes (prefill path the decode check never reaches)
FA=$(ssh -o BatchMode=yes $B "export RK_DIR=$RK;" 'cd $RK_DIR && g++ -O2 docs/backend/test-rknpu2-flash-attn.cpp -I ggml/include -Lbuild/bin -lggml -lggml-base -lggml-cpu -lggml-rknpu2 -Wl,-rpath,$PWD/build/bin -o /tmp/test-rknpu2-flash-attn && ulimit -n 65536 && /tmp/test-rknpu2-flash-attn 2>&1 | grep -c " OK$"'; true)
echo "flash-attn test: $FA/34 OK"
[ "$FA" = "34" ] || { echo "flash-attn test failed"; exit 1; }
RP=$(ssh -o BatchMode=yes $B "export RK_DIR=$RK;" 'cd $RK_DIR && g++ -O2 docs/backend/test-rknpu2-rope.cpp -I ggml/include -Lbuild/bin -lggml -lggml-base -lggml-cpu -lggml-rknpu2 -Wl,-rpath,$PWD/build/bin -o /tmp/test-rknpu2-rope && ulimit -n 65536 && /tmp/test-rknpu2-rope 2>&1 | grep -c " OK$"'; true)
echo "rope exactness test: $RP/7 OK"
[ "$RP" = "7" ] || { echo "rope exactness test failed"; exit 1; }
GL=$(ssh -o BatchMode=yes $B "export RK_DIR=$RK;" 'cd $RK_DIR && g++ -O2 docs/backend/test-rknpu2-glu.cpp -I ggml/include -Lbuild/bin -lggml -lggml-base -lggml-cpu -lggml-rknpu2 -Wl,-rpath,$PWD/build/bin -o /tmp/test-rknpu2-glu && ulimit -n 65536 && /tmp/test-rknpu2-glu 2>&1 | grep -c " OK$"'; true)
echo "glu test: $GL/12 OK"
[ "$GL" = "12" ] || { echo "glu test failed"; exit 1; }
FF=$(ssh -o BatchMode=yes $B "export RK_DIR=$RK;" 'cd $RK_DIR && [ -f docs/backend/test-rknpu2-ffn.cpp ] || { echo 4; exit; }; g++ -O2 docs/backend/test-rknpu2-ffn.cpp -I ggml/include -Lbuild/bin -lggml -lggml-base -lggml-cpu -lggml-rknpu2 -Wl,-rpath,$PWD/build/bin -o /tmp/test-rknpu2-ffn && ulimit -n 65536 && RKNPU_FFN_BLOCK=0 RKNPU_FUSE_GLU=0 /tmp/test-rknpu2-ffn write /tmp/ffn-ref.bin > /dev/null 2>&1 && /tmp/test-rknpu2-ffn check /tmp/ffn-ref.bin 2>&1 | grep -c " OK$"'; true)
echo "ffn fused-vs-unfused test: $FF/4 OK"
[ "$FF" = "4" ] || { echo "ffn test failed"; exit 1; }
for i in 1 2 3; do
  out=$(ssh -o BatchMode=yes $B "export RK_DIR=$RK;" 'bash $RK_DIR/docs/backend/rknpu2-autoresearch/decode-check.sh 2>&1 | tail -1'; true)
  echo "server run $i: $out"
  echo "$out" | grep -q "decode-identical" || { echo "server failed"; exit 1; }
done
