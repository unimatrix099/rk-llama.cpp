#!/bin/bash
# Speed experiment harness: N llama-tts runs of one fixed sentence with the stage profile, on top of omni-npu.env.
# Prints per run: stage averages (ms), generation speed, and the md5 of the audio (to see whether it is unchanged).
# usage: [VAR=... ] bench.sh <tag> [runs] [extra llama-tts args]     env: CFG (default omni-npu), B (build dir), PROF=1 (by-name NPU profile)  CORES (default 4-7), T (threads, default 4)
ulimit -n 65536
TAG=$1; N=${2:-3}; shift; shift
B=${B:-~/rk-llama.cpp-omni/build}
M=~/models/lfm3; O=~/omni-tests; mkdir -p $O/bench
TEXT=${TEXT:-"The quick brown fox jumps over the lazy dog, and then it runs back home through the quiet forest before the sun goes down."}
cd $O
for r in $(seq 1 $N); do
  ( ARGS=; MODEL=LFM3-Omni-2B-Q4_0; set -a; . ./${CFG:-omni-npu}.env; set +a
    [ -n "$PROF" ] && export RKNPU_PROFILE=1 MTMD_ENC_PROF=1
    LFM3A_PROF=1 taskset -c ${CORES:-4-7} $B/bin/llama-tts -m $M/$MODEL.gguf -mm $M/mmproj-LFM3-Omni-2B-Q8_0.gguf -t ${T:-4} \
      -p "$TEXT" -o $O/bench/$TAG-$r.wav --seed 1 $ARGS "$@" > $O/bench/$TAG-$r.log 2>&1 )
  L=$O/bench/$TAG-$r.log
  st=$(grep "^lfm3a-prof [a-z]" $L | awk '{printf "%s %.2f  ", $2, $(NF-1)}')
  sp=$(grep -o "audio time = [0-9.]*x" $L | grep -o "[0-9.]*x")
  fr=$(grep -o "generated [0-9]* frames" $L | grep -o "[0-9]*")
  echo "$TAG run $r: $st| frames $fr speed $sp md5 $(md5sum < $O/bench/$TAG-$r.wav | cut -c1-8) temp $(($(cat /sys/class/thermal/thermal_zone0/temp)/1000))C"
done
