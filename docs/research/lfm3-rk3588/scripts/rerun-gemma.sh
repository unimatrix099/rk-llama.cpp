#!/usr/bin/env bash
ulimit -n 65536
OUT=$HOME/bench-logs/2026-11-29-lfm3; D=$HOME/eval-data
UP=$HOME/llama.cpp-upstream/build/bin; FK=$HOME/rk-llama.cpp-rebase/build/bin
GEM=$HOME/models/gemma-4-E4B-it-Q4_0-ggmlorg.gguf
log() { echo "[$(date +%T)] $*" | tee -a "$OUT/progress.txt"; }
for cfg in "gemma-npu $FK" "gemma-cpu $UP"; do
  set -- $cfg; label=$1 bin=$2
  for t in "truthfulqa truthful-qa-validation.bin 500" "arc-c arc-challenge-validation.bin 0" "arc-e arc-easy-validation.bin 500"; do
    set -- $t; n=""; [ $3 -gt 0 ] && n="--multiple-choice-tasks $3"
    log "$label $1 (np16 c1024)"
    timeout 14400 taskset -c 4-7 $bin/llama-perplexity -m $GEM -c 1024 -np 16 -t 4 --multiple-choice $n -f $D/$2 > "$OUT/task-$label-$1-np16.txt" 2>&1
    echo "rc=$?" >> "$OUT/task-$label-$1-np16.txt"
  done
done
log "rerun gemma done"
