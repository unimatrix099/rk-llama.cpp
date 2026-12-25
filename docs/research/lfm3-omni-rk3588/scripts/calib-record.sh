#!/bin/bash
# Records the decoder inputs of spoken conversations for GPTQ calibration (gptq-w4 --calib-inputs): the questions of
# calib-questions.txt are spoken by llama-tts, then answered over /v1/realtime by the Q8_0 backbone on the CPU,
# each alone and in conversations of six. Output: ~/omni-tests/calib-inputs.bin. Not the test questions.
ulimit -n 65536
B=${B:-~/rk-llama.cpp-omni/build}; M=~/models/lfm3; O=~/omni-tests; PY=~/venv-lfm3/bin/python; PORT=8099
mkdir -p $O/calq $O/calr; cd $O
i=0
while IFS= read -r text; do
  i=$((i+1)); v=male; [ $((i % 2)) = 0 ] && v=female
  [ -s calq/c$i.wav ] || RKNPU_CPU_DECODE=1000000 taskset -c 4-7 $B/bin/llama-tts -m $M/LFM3-Omni-2B-Q4_0.gguf -mm $M/mmproj-LFM3-Omni-2B-Q8_0.gguf -t 4 \
    -p "$text" -o calq/c$i.wav --seed $((100 + i)) --tts-voice $v > calq/c$i.log 2>&1
done < calib-questions.txt
echo "questions: $(ls calq/*.wav | wc -l)"
LLAMA_DUMP_DECODE_INPUTS=$O/calib-inputs.bin ./serve.sh q8cpu --seed 11 || exit 1
for n in $(seq 1 $i); do $PY rt2.py $PORT calr/s$n calq/c$n.wav; done > calib-record.txt 2>&1
for c in 0 1 2 3; do
  SYSTEM="You are a friendly voice assistant. Keep your answers short." $PY rt2.py $PORT calr/conv$c $(for k in 1 2 3 4 5 6; do echo calq/c$((c * 12 + k * 2 - 1)).wav; done) >> calib-record.txt 2>&1
done
kill $(cat server.pid); sleep 4
/bin/rm -f calr/*.wav
ls -la calib-inputs.bin; grep -c "x real time" calib-record.txt
touch calib-record.done
