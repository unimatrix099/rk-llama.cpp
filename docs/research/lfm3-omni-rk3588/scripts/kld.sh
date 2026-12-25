#!/bin/bash
# KLD of the LFM3-Omni backbone on text (wikitext-2 test, c512 x 8) against the Q8_0 file on the CPU (upstream build).
# usage: kld.sh <cfg> [...]      a cfg is NAME.env in ~/omni-tests (MODEL= picks the file); the reference is made once
ulimit -n 65536
B=${B:-~/rk-llama.cpp-omni/build}
UP=~/llama.cpp-upstream/build
M=~/models/lfm3; W=~/wikitext-2-raw/wiki.test.raw; O=~/omni-tests; R=$O/kld-ref-omni-q8-cpu-8ch.bin
cd $O
[ -s $R ] || taskset -c 4-7 $UP/bin/llama-perplexity -m $M/LFM3-Omni-2B-Q8_0.gguf -f $W -c 512 --chunks 8 -t 4 --kl-divergence-base $R > kld-ref.log 2>&1
for cfg in "$@"; do
  ( ARGS=; MODEL=LFM3-Omni-2B-Q4_0; set -a; . ./$cfg.env; set +a
    taskset -c 4-7 $B/bin/llama-perplexity -m $M/$MODEL.gguf -f $W -c 512 --chunks 8 -t 4 --kl-divergence-base $R --kl-divergence > kld-$cfg.log 2>&1 )
  printf '%-14s %s | %s | %s\n' "$cfg" "$(grep -o 'Mean    KLD:.*' kld-$cfg.log)" "$(grep -o 'Same top p:.*' kld-$cfg.log)" "$(grep -o 'Mean PPL(Q)  .*' kld-$cfg.log | cut -c1-40)"
done
