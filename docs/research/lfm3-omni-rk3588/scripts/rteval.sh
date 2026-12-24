#!/bin/bash
# Realtime check: the spoken questions (mkq.sh) as turns of /v1/realtime sessions, one session per question and one
# session with all of them as a conversation; each reply's audio is transcribed (qwen3-asr-0.6b, CPU) next to its text.
# usage: rteval.sh <cfg>
cfg=$1
O=~/omni-tests; PY=~/venv-lfm3/bin/python; PORT=8099; A=~/haru/speech.cpp/build/speech
mkdir -p $O/rt
$O/serve.sh $cfg || exit 1
cd $O
for q in q/q*.wav; do n=$(basename $q .wav); $PY rt2.py $PORT rt/$cfg-$n $q; done
echo "-- one conversation"
$PY rt2.py $PORT rt/$cfg-conv q/q*.wav
echo "== peak RSS: $(grep -m1 -o 'VmHWM.*' /proc/$(cat $O/server.pid)/status)"
kill $(cat $O/server.pid); sleep 3
echo "-- transcripts of the replies"
for w in rt/$cfg-q*-t1.wav rt/$cfg-conv-t*.wav; do
  [ -s $w ] && echo "$(basename $w): $(cd ~/haru && SPEECH_RKNPU= taskset -c 4-7 $A asr qwen3-asr-0.6b --device cpu --language en $O/$w 2>/dev/null | tail -1)"
done
