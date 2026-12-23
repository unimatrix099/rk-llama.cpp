#!/bin/bash
# End-to-end check of Haru-4B on the CPU and on the NPU: each test question (a spoken clip followed by silence)
# is answered by both, and the answer's audio is transcribed by qwen3-asr-0.6b so that the speech can be compared
# with the text the model wrote beside it.
cd ~/haru
ulimit -n 65536
S=./speech.cpp/build/speech
M=models/Haru-4B-Q8_0.gguf
mkdir -p tests/e2e
python3 - <<'EOF'
import wave, os
src = {"q1": "q-image", "q2": "cmd0-male", "q3": "cmd1-female", "q4": "cmd3-female"}
for tag, name in src.items():
    w = wave.open(os.path.expanduser("~/lfm3-tests/%s.wav" % name)); p = w.getparams(); a = w.readframes(w.getnframes())
    o = wave.open("tests/e2e/%s.wav" % tag, "wb"); o.setparams(p)
    o.writeframes(b"\0" * (p.sampwidth * p.nchannels * p.framerate) + a + b"\0" * (p.sampwidth * p.nchannels * p.framerate * 10)); o.close()
EOF
talk() { # talk TAG QUESTION
  taskset -c 4-7 $S talk $M --device cpu --threads 4 --language en --name Haru --persona "A friendly, helpful assistant who answers briefly." \
    --seed 1 --max-seconds 120 -o tests/e2e/$1.wav tests/e2e/$2.wav 2>&1 | grep -v "^Loaded"
}
asr() { SPEECH_RKNPU= taskset -c 4-7 $S asr qwen3-asr-0.6b --device cpu --language en "$1" 2>/dev/null | tail -1; }
for q in ${QS:-q1 q2 q3 q4}; do
  echo "=== $q   question (ASR): $(asr tests/e2e/$q.wav)"
  if [ -z "$NOCPU" ]; then
  echo "--- CPU"
  ( unset SPEECH_RKNPU; talk $q-cpu $q )
  echo "    reply audio (ASR): $(asr tests/e2e/$q-cpu.wav)"
  fi
  for cfg in ${CFGS:-npu}; do
    echo "--- $cfg"
    ( set -a; . ./$cfg.env; set +a; talk $q-$cfg $q )
    echo "    reply audio (ASR): $(asr tests/e2e/$q-$cfg.wav)"
  done
done
