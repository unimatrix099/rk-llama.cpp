#!/bin/bash
# Runs every LFM3 test on the board. CPU only (upstream llama.cpp), A76 cores, 4 threads.
# Usage: run_all.sh [section ...]   sections: bench text vl d1 audio omni   (default: all)
ulimit -n 65536
# BIN: the build (default upstream CPU; ~/rk-llama.cpp-lfm3/build/bin for the NPU branch). TEXTM/VLM/D1M pick
# the model files and RUNENV/D1ENV the backend environment (e.g. RKNPU_HYBRID=W8A8_STANDARD for a Q4_0 file)
L=${BIN:-~/llama.cpp-upstream/build/bin}
RUNENV=${RUNENV:-X=1}; D1ENV=${D1ENV:-$RUNENV}
VLARGS=${VLARGS:-}   # extra args for the vision servers, e.g. "-mmdev RKNPU" (vision tower on the NPU)
M=~/models/lfm3
T=~/lfm3-tests
TEXTM=${TEXTM:-LFM3-1.7B-QAD-Q4_0}; VLM=${VLM:-LFM3-VL-2B-QAD-Q4_0}; D1M=${D1M:-d1-2B-Q4_0}
PY=~/venv-lfm3/bin/python
PORT=8099
mkdir -p $T
cd $T

serve() {  # serve <log-name> <args...>
  local name=$1; shift
  env ${SRVENV:-$RUNENV} taskset -c 4-7 $L/llama-server --port $PORT -t 4 -c 8192 --no-webui "$@" > $T/server-$name.txt 2>&1 &
  SRV=$!
  for i in $(seq 1 120); do
    curl -sf http://127.0.0.1:$PORT/health > /dev/null && { echo "== $name up after ${i}s, RSS $(ps -o rss= -p $SRV | awk '{printf "%.0f MiB", $1/1024}')"; return 0; }
    kill -0 $SRV 2>/dev/null || { echo "== $name server died"; tail -20 $T/server-$name.txt; return 1; }
    sleep 1
  done
  echo "== $name did not start"; return 1
}
stop() { echo "== peak RSS: $(grep -m1 -o 'VmHWM.*' /proc/$SRV/status 2>/dev/null)"; kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 3; }
rss() { echo "== RSS now $(ps -o rss= -p $SRV | awk '{printf "%.0f MiB", $1/1024}')"; }

SECTIONS=${@:-bench text textnr vl d1 audio omni}
for s in $SECTIONS; do case $s in
bench)
  echo "######## llama-bench (pp512 / tg128, -t 4, A76)"
  for m in LFM3-1.7B-QAD-Q4_0 LFM3-VL-2B-QAD-Q4_0 LFM3-Omni-2B-Q4_0 LFM3-Audio-2B-Q4_0 d1-2B-Q4_0; do
    taskset -c 4-7 $L/llama-bench -m $M/$m.gguf -p 512 -n 128 -r 3 -t 4 2>/dev/null | grep -E '^\|' | sed "s/^/[$m] /"
  done ;;
text)
  echo "######## LFM3-1.7B: tool calling"
  serve text -m $M/$TEXTM.gguf --jinja && { $PY lfm3test.py text-tools $PORT; rss; stop; } ;;
textnr)
  echo "######## LFM3-1.7B: tool calling, --reasoning off"
  serve textnr -m $M/$TEXTM.gguf --jinja --reasoning off && { $PY lfm3test.py text-tools $PORT; stop; } ;;
vl)
  echo "######## LFM3-VL-2B: images"
  serve vl -m $M/$VLM.gguf --mmproj $M/mmproj-LFM3-VL-2B-Q8_0.gguf $VLARGS --jinja --reasoning off && { $PY lfm3test.py vision $PORT; $PY lfm3test.py vision-tool $PORT; rss; stop; } ;;
d1)
  echo "######## d1-2B: decisions"
  SRVENV=$D1ENV serve d1 -m $M/$D1M.gguf --mmproj $M/mmproj-d1-2B-Q8_0.gguf $VLARGS && { $PY lfm3test.py decision $PORT; rss; stop; } ;;
audio)
  echo "######## LFM3-Audio-2B: speech out (makes the voice commands), speech in"
  serve audio -m $M/LFM3-Audio-2B-Q4_0.gguf --mmproj $M/mmproj-LFM3-Audio-2B-Q8_0.gguf --jinja && {
    $PY lfm3test.py tts $PORT; $PY lfm3test.py tts-extra $PORT; $PY lfm3test.py asr $PORT
    $PY lfm3test.py voice-tools $PORT
    $PY rt.py $PORT $T/cmd0-female.wav tools
    $PY rt.py $PORT $T/q-image.wav speak $T/audio-reply.wav
    rss; stop; } ;;
omni)
  echo "######## LFM3-Omni-2B: voice commands + images + speech out"
  serve omni -m $M/LFM3-Omni-2B-Q4_0.gguf --mmproj $M/mmproj-LFM3-Omni-2B-Q8_0.gguf --jinja --reasoning off && {
    $PY lfm3test.py asr $PORT
    $PY lfm3test.py voice-tools $PORT
    $PY lfm3test.py text-tools $PORT
    $PY lfm3test.py vision $PORT
    $PY lfm3test.py voice-image $PORT
    for i in 0 1 2 3; do $PY rt.py $PORT $T/cmd$i-female.wav tools; done
    $PY rt.py $PORT $T/q-image.wav speak $T/omni-reply.wav
    rss; stop; } ;;
audiort)
  echo "######## LFM3-Audio-2B: realtime"
  serve audio -m $M/LFM3-Audio-2B-Q4_0.gguf --mmproj $M/mmproj-LFM3-Audio-2B-Q8_0.gguf --jinja && {
    $PY rt.py $PORT $T/cmd0-female.wav tools
    $PY rt.py $PORT $T/q-image.wav speak $T/audio-reply.wav
    stop; } ;;
omni2)
  echo "######## LFM3-Omni-2B: images, voice+image, realtime"
  serve omni -m $M/LFM3-Omni-2B-Q4_0.gguf --mmproj $M/mmproj-LFM3-Omni-2B-Q8_0.gguf --jinja --reasoning off && {
    $PY lfm3test.py vision $PORT
    $PY lfm3test.py vision-tool $PORT
    $PY lfm3test.py voice-image $PORT
    for i in 0 1 2 3 4 5 6; do $PY rt.py $PORT $T/cmd$i-female.wav tools; done
    $PY rt.py $PORT $T/q-image.wav speak $T/omni-reply.wav
    $PY rt.py $PORT $T/cmd6-female.wav speak $T/omni-reply2.wav
    rss; stop; } ;;
vl2)
  for cap in 0 256 128; do
    extra=""; [ $cap -gt 0 ] && extra="--image-max-tokens $cap"
    echo "######## LFM3-VL-2B: images, --reasoning off, image cap ${cap:-none}"
    serve vl -m $M/$VLM.gguf --mmproj $M/mmproj-LFM3-VL-2B-Q8_0.gguf --jinja --reasoning off $extra && { $PY lfm3test.py vision $PORT; $PY lfm3test.py vision-tool $PORT; stop; }
  done ;;
omni3)
  echo "######## LFM3-Omni-2B: voice+image with image cap 256"
  serve omni -m $M/LFM3-Omni-2B-Q4_0.gguf --mmproj $M/mmproj-LFM3-Omni-2B-Q8_0.gguf --jinja --reasoning off --image-max-tokens 256 && { $PY lfm3test.py voice-image $PORT; $PY lfm3test.py vision $PORT; stop; } ;;
esac; done
echo ALL-DONE
