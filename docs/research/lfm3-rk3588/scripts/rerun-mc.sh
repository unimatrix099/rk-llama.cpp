#!/usr/bin/env bash
ulimit -n 65536
OUT=$HOME/bench-logs/2026-11-29-lfm3; D=$HOME/eval-data
UP=$HOME/llama.cpp-upstream/build/bin; FK=$HOME/rk-llama.cpp-rebase/build/bin
L=$HOME/models/lfm3; GEM=$HOME/models/gemma-4-E4B-it-Q4_0-ggmlorg.gguf
log() { echo "[$(date +%T)] $*" | tee -a "$OUT/progress.txt"; }
for cfg in "lfm $UP $L/LFM3-1.7B-QAD-Q4_0.gguf" "vl $UP $L/LFM3-VL-2B-QAD-Q4_0.gguf" "gemma-npu $FK $GEM" "gemma-cpu $UP $GEM"; do
  set -- $cfg; label=$1 bin=$2 m=$3
  for t in "truthfulqa truthful-qa-validation.bin 500" "arc-c arc-challenge-validation.bin 0" "arc-e arc-easy-validation.bin 500"; do
    set -- $t; n=""; [ $3 -gt 0 ] && n="--multiple-choice-tasks $3"
    log "$label $1 (np16)"
    timeout 14400 taskset -c 4-7 $bin/llama-perplexity -m $m -c 2048 -np 16 -t 4 --multiple-choice $n -f $D/$2 > "$OUT/task-$label-$1-np16.txt" 2>&1
    echo "rc=$?" >> "$OUT/task-$label-$1-np16.txt"
  done
done
log "rerun done"
