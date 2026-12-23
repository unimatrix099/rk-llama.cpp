#!/bin/bash
# usage: exp.sh TAG [ENV=VAL ...]
# Times Haru's stages with the given environment, then runs the test conversation teacher-forced on the CPU
# reference (tests/ref.bin) and prints how far the frames are from it.
tag=$1; shift
cd ~/haru
ulimit -n 65536
echo "== $tag"
env "$@" RKNPU_LMHEAD_W4=0 taskset -c 4-7 ./speech.cpp/build/haru-timing models/${MODEL:-Haru-4B-Q8_0.gguf} cpu none ~/lfm3-tests/q-image.wav 1 600 2>&1 \
  | grep -E '^\{|error|ASSERT' | sed 's/.*"step_p50"/  step_p50/;s/,"gpu.*//;s/"step_p9[09]":[0-9.]*,//g;s/"late":[0-9]*,//'
if [ -z "$NOACC" ]; then
  env "$@" RKNPU_LMHEAD_W4=0 HARU_FORCE=tests/ref.bin HARU_DUMP=tests/$tag.bin taskset -c 4-7 ./speech.cpp/build/speech talk models/${MODEL:-Haru-4B-Q8_0.gguf} \
    --device cpu --threads 4 --language en --name Haru --persona "A friendly, helpful assistant who answers briefly." --seed 1 --max-seconds 120 \
    -o tests/$tag.wav tests/q1.wav 2>&1 | grep -E 'error|ASSERT'
  echo -n "  "; ~/venv-convert/bin/python haru_cmp.py tests/ref.bin tests/$tag.bin
  /bin/rm -f tests/$tag.bin
fi
