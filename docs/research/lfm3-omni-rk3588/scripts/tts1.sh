#!/bin/bash
# One llama-tts run. Usage: tts1.sh <build-dir> <tag> [extra llama-tts args...]   (env is inherited)
ulimit -n 65536
B=$1; TAG=$2; shift 2
M=~/models/lfm3
O=~/omni-tests; mkdir -p $O
TEXT=${TEXT:-"The quick brown fox jumps over the lazy dog, and then it runs back home through the quiet forest before the sun goes down."}
S=$(date +%s.%N)
taskset -c 4-7 $B/bin/llama-tts -m $M/${MODEL:-LFM3-Omni-2B-Q4_0}.gguf -mm $M/mmproj-LFM3-Omni-2B-Q8_0.gguf -t 4 \
  -p "$TEXT" -o $O/$TAG.wav --seed 1 "$@" > $O/$TAG.log 2>&1
RC=$?
E=$(date +%s.%N)
python3 - "$O/$TAG.wav" $S $E $RC <<'PY'
import sys, wave
p, s, e, rc = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
try:
    w = wave.open(p); secs = w.getnframes() / w.getframerate()
    print(f"rc={rc} audio {secs:.2f}s @{w.getframerate()}Hz, wall {e-s:.2f}s (incl. load), wall/audio {(e-s)/secs:.2f}")
except Exception as ex:
    print(f"rc={rc} no wav: {ex}; wall {e-s:.2f}s")
PY
