#!/usr/bin/env bash
# LFM3 guard for the RKNPU2 branch (mirrors docs/backend/rknpu2-autoresearch/cpu-npu-2/guard.sh); stops at the first
# failed check. Configuration under test: LFM3_NPU_CFG = LFM3-1.7B Q8_0 with RKNPU_LMHEAD_W4=0
# (docs/research/lfm3-rk3588/npu.md).
#  1. backend unit tests
#  2. offload census: every LFM3 weight class and the fused ops on the NPU, also with a unified KV cache (-kvu, the
#     default llama-server); the LFM3-VL vision tower with -mmdev RKNPU
#  3. quality: KLD vs CPU Q8_0 logits (4 chunks of 512, reference made on the fly with upstream CPU llama.cpp)
#     <= 0.0324 (Task 5: 0.0308 x 1.05) and same-top >= 89.86% (Task 5: 91.86 - 2)
#  4. NPU kernel tests: flash attention 34/34, RoPE 7/7, GLU 12/12, fused FFN (GEGLU/SWIGLU) vs unfused 4/4
#  5. llama-server long prompt: one ~26k-token needle prompt through the default server (-c 40960) is answered
#  6. llama-server smoke: the 7-prompt tool-call set, 3 runs, each >= 6/7 (Task 7 score with reasoning on)
set -euo pipefail
RK=${RK_DIR:-'~/rk-llama.cpp-lfm3'}
UP=${UP_DIR:-'~/llama.cpp-upstream'}
B=${RKNPU_BOARD:-pi@192.168.0.178}
ENV="RKNPU_LMHEAD_W4=0"
on_board() { ssh -o BatchMode=yes $B "export RK_DIR=$RK UP_DIR=$UP $ENV; ulimit -n 65536;" "$1"; }
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/docs/backend"
for t in check-dispatch check; do make -s -f Makefile.rknpu2-tools $t 2>&1 | grep -q "0 failures" || { echo "unit $t failed"; exit 1; }; done
if [ "$(uname -m)" = aarch64 ]; then make -s -f Makefile.rknpu2-tools check-prep 2>&1; else on_board 'cd $RK_DIR/docs/backend && make -s -f Makefile.rknpu2-tools check-prep 2>&1'; fi | grep -q "0 failures" || { echo "unit check-prep failed"; exit 1; }
echo "unit tests: OK"

C=$(on_board 'cd $RK_DIR && bash docs/backend/rknpu2-lfm3/offload-census.sh ~/models/lfm3/LFM3-1.7B-Q8_0.gguf docs/backend/rknpu2-lfm3/expected-lfm3-1.7b.txt 2>&1 | tail -1'; true)
echo "census lfm3-1.7b: $C"; [ "$C" = "CENSUS PASS" ] || { echo "census failed"; exit 1; }
C=$(on_board 'cd $RK_DIR && bash docs/backend/rknpu2-lfm3/offload-census.sh ~/models/lfm3/LFM3-1.7B-Q8_0.gguf docs/backend/rknpu2-lfm3/expected-lfm3-1.7b.txt -kvu 2>&1 | tail -1'; true)
echo "census lfm3-1.7b, unified KV cache (default llama-server): $C"; [ "$C" = "CENSUS PASS" ] || { echo "unified-cache census failed"; exit 1; }
C=$(on_board 'cd $RK_DIR && bash docs/backend/rknpu2-lfm3/vl-census.sh ~/models/lfm3/LFM3-VL-2B-Q8_0.gguf ~/models/lfm3/mmproj-LFM3-VL-2B-Q8_0.gguf ~/lfm3-tests/imgset/chart3.png 2>&1 | tail -1'; true)
echo "census lfm3-vl: $C"; [ "$C" = "VL CENSUS PASS" ] || { echo "vl census failed"; exit 1; }

Q=$(on_board 'M=~/models/lfm3/LFM3-1.7B-Q8_0.gguf; W=~/wikitext-2-raw/wiki.test.raw; R=$(mktemp /tmp/kld-lfm3.XXXXXX)
  taskset -c 4-7 $UP_DIR/build/bin/llama-perplexity -m $M -f $W -c 512 --chunks 4 -t 4 --kl-divergence-base $R > /dev/null 2>&1
  k=$(taskset -c 4-7 $RK_DIR/build/bin/llama-perplexity -m $M -f $W -c 512 --chunks 4 -t 4 --kl-divergence-base $R --kl-divergence 2>&1)
  rm -f $R
  kld=$(echo "$k" | grep -E "^Mean +KLD" | grep -oE "[0-9]+\.[0-9]+" | head -1)
  top=$(echo "$k" | grep -E "^Same top p" | grep -oE "[0-9]+\.[0-9]+" | head -1)
  echo "$kld $top"')
read -r KLD TOP <<< "$Q"
echo "kld=$KLD same_top=$TOP"
python3 -c "import sys; k,t=$KLD,$TOP; sys.exit(0 if (k <= 0.0324 and t >= 89.86) else 1)" || { echo "quality gate failed"; exit 1; }

for spec in "flash-attn:34" "rope:7" "glu:12"; do
  name=${spec%%:*}; want=${spec##*:}
  n=$(on_board "cd \$RK_DIR && g++ -O2 docs/backend/test-rknpu2-$name.cpp -I ggml/include -Lbuild/bin -lggml -lggml-base -lggml-cpu -lggml-rknpu2 -Wl,-rpath,\$PWD/build/bin -o /tmp/test-rknpu2-$name && /tmp/test-rknpu2-$name 2>&1 | grep -c ' OK\$'"; true)
  echo "$name test: $n/$want OK"; [ "$n" = "$want" ] || { echo "$name test failed"; exit 1; }
done

F=$(on_board "cd \$RK_DIR && g++ -O2 docs/backend/test-rknpu2-ffn.cpp -I ggml/include -Lbuild/bin -lggml -lggml-base -lggml-cpu -lggml-rknpu2 -Wl,-rpath,\$PWD/build/bin -o /tmp/test-rknpu2-ffn && RKNPU_FFN_BLOCK=0 RKNPU_FUSE_GLU=0 /tmp/test-rknpu2-ffn write /tmp/ffn-ref.bin > /dev/null 2>&1 && /tmp/test-rknpu2-ffn check /tmp/ffn-ref.bin 2>&1 | grep -c ' OK\$'"; true)
echo "ffn fused-vs-unfused test: $F/4 OK"; [ "$F" = "4" ] || { echo "ffn test failed"; exit 1; }

S=$(on_board 'cd $RK_DIR && bash docs/backend/rknpu2-lfm3/server-long.sh ~/models/lfm3/LFM3-1.7B-Q8_0.gguf 2>&1 | tail -1'; true)
echo "server long prompt: $S"; [ "$S" = "SERVER LONG PASS" ] || { echo "server long prompt failed"; exit 1; }

for i in 1 2 3; do
  s=$(on_board 'cd ~/lfm3-tests && BIN=$RK_DIR/build/bin TEXTM=LFM3-1.7B-Q8_0 RUNENV=RKNPU_LMHEAD_W4=0 timeout 1500 bash $RK_DIR/docs/research/lfm3-rk3588/scripts/run_all.sh text 2>&1 | grep -oE "tool-call score: [0-9]+/7"'; true)
  echo "server run $i: $s"
  n=$(echo "$s" | grep -oE "[0-9]+/7" | cut -d/ -f1); [ -n "$n" ] && [ "$n" -ge 6 ] || { echo "server smoke failed"; exit 1; }
done
echo "rc=0"
