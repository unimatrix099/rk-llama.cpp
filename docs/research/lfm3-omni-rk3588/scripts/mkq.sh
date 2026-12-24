#!/bin/bash
# Speaks questions.txt with LFM3-Omni on the CPU (male voice) to make the user turns of the realtime test: ~/omni-tests/q/q<n>.wav
ulimit -n 65536
B=${B:-~/rk-llama.cpp-omni/build}; M=~/models/lfm3; O=~/omni-tests; mkdir -p $O/q
i=0
while IFS= read -r text; do
  i=$((i+1))
  [ -s $O/q/q$i.wav ] || RKNPU_CPU_DECODE=1000000 taskset -c 4-7 $B/bin/llama-tts -m $M/LFM3-Omni-2B-Q4_0.gguf -mm $M/mmproj-LFM3-Omni-2B-Q8_0.gguf -t 4 \
    -p "$text" -o $O/q/q$i.wav --seed 7 --tts-voice male > $O/q/q$i.log 2>&1
done < $O/questions.txt
ls $O/q/*.wav | wc -l
