#!/bin/bash
# usage: run.sh OUT_TAG [ENV=VAL ...]   (file-based conversation, seed 1; dumps frames to tests/TAG.bin)
tag=$1; shift
ulimit -n 65536
cd ~/haru
env "$@" HARU_DUMP=tests/$tag.bin taskset -c 4-7 ./speech.cpp/build/speech talk models/${MODEL:-Haru-4B-Q8_0.gguf} --device cpu --threads 4 --language en --name Haru --persona "A friendly, helpful assistant who answers briefly." --seed 1 --max-seconds 120 -o tests/$tag.wav tests/${Q:-q1}.wav 2>&1 | tail -2
