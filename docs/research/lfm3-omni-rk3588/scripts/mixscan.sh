#!/bin/bash
# usage: mixscan.sh <name> <regex>   mixed codes: files matching the regex (grep -E on the file name) come from
# w4-gptq-q4, the rest from w4-gptq; then the failing reply replayed and the spoken tool commands (chat and realtime)
name=$1; re=$2
cd ~/omni-tests
T=~/lfm3-tests; PY=~/venv-lfm3/bin/python; PORT=8099
d=w4-mix-$name; /bin/rm -rf $d; mkdir -p $d
n=0
for f in w4-gptq/*; do
  b=$(basename $f)
  if echo "$b" | grep -Eq "$re"; then ln -sf $PWD/w4-gptq-q4/$b $d/$b; n=$((n+1)); else ln -sf $PWD/$f $d/$b; fi
done
sed -e "s#^RKNPU_W4_CODES=.*#RKNPU_W4_CODES=/home/pi/omni-tests/$d#" -e "/^LFM3A_FINISH_SPEECH/d" omni-npu.env > omni-npu-mx.env
LFM3A_TRACE_IN=$PWD/hunt/trace-s3-q4.txt ./one.sh omni-npu-mx mx-$name 3 4 > /dev/null
/bin/rm -f hunt/mx-$name-s3-q4-t1.wav
ie=$(grep txtlog hunt/mx-$name-s3.eos | tail -1 | awk '{printf "text_end %.3f im_end %.3f", $11, $13}')
./serve.sh omni-npu-mx > /dev/null || exit 1
( cd $T; $PY lfm3test.py voice-tools $PORT; $PY rt.py $PORT $T/cmd6-female.wav tools ) > mx-$name.log 2>&1
kill $(cat server.pid); sleep 3
echo "$name ($n files): failing reply $ie | $(grep -o 'tool-call score: .*' mx-$name.log) | cmd6 chat: $(grep 'How many' mx-$name.log | grep -o 'PASS\|FAIL') | cmd6 realtime: $(grep realtime-tools mx-$name.log | grep -o "calls=.*" | cut -c1-70)" | tee -a mixscan-results.txt
