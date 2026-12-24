#!/bin/bash
# The agent tests of docs/research/lfm3-rk3588 (lfm3test.py, rt.py in ~/lfm3-tests) against LFM3-Omni in one configuration.
# usage: agent.sh <cfg>
cfg=$1
O=~/omni-tests; T=~/lfm3-tests; PY=~/venv-lfm3/bin/python; PORT=8099
$O/serve.sh $cfg || exit 1
cd $T
$PY lfm3test.py asr $PORT
$PY lfm3test.py voice-tools $PORT
$PY lfm3test.py text-tools $PORT
$PY lfm3test.py vision $PORT
for i in 0 1 2 3 4 5 6; do $PY rt.py $PORT $T/cmd$i-female.wav tools; done
$PY rt.py $PORT $T/q-image.wav speak $O/rt-$cfg-q-image.wav
$PY rt.py $PORT $T/cmd6-female.wav speak $O/rt-$cfg-cmd6.wav
echo "== peak RSS: $(grep -m1 -o 'VmHWM.*' /proc/$(cat $O/server.pid)/status)"
kill $(cat $O/server.pid); sleep 3
