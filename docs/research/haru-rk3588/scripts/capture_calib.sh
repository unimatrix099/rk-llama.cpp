#!/bin/bash
# Runs every calibration session (make_calib_audio.py, copied to the board's ~/haru/calib) through Haru-4B Q8_0 on the
# board's CPU with HARU_CAPTURE, and fetches each session's captured matrix-product inputs to <out dir> here.
# Odd sessions run with a character card, even ones without; each has its own seed.
# usage: capture_calib.sh <sessions.tsv> <out dir>      (host "rk3588" in ~/.ssh/config)
set -u
tsv=$1; out=$2
mkdir -p "$out"
i=0
while IFS=$'\t' read -r file lang secs text; do
  i=$((i + 1))
  name=${file%.wav}
  if [ -s "$out/$name.bin" ]; then echo "$name: already fetched"; continue; fi
  card=""
  if [ $((i % 2)) = 1 ]; then card='--name Haru --persona "A friendly, helpful assistant who answers briefly."'; fi
  ssh -n rk3588 "cd ~/haru && mkdir -p cap && /bin/rm -f cap/$name.bin && HARU_CAPTURE=cap/$name.bin taskset -c 4-7 ./speech.cpp/build/speech talk models/Haru-4B-Q8_0.gguf --device cpu --threads 4 --language $lang $card --seed $i --max-seconds 120 -o cap/$name.wav calib/$file 2>&1 | tr '\n' ' ' | cut -c1-300; echo"
  scp -q "rk3588:haru/cap/$name.bin" "$out/$name.bin.part" && mv "$out/$name.bin.part" "$out/$name.bin" && ssh -n rk3588 "/bin/rm -f ~/haru/cap/$name.bin"
  echo "$name: $(stat -c %s "$out/$name.bin") bytes"
done < "$tsv"
echo "capture finished"
