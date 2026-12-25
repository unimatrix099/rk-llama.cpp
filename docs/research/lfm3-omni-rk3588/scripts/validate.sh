#!/bin/bash
# usage: validate.sh <cfg> <codes dir> [quick]   full check of a codes folder as configuration <cfg> (omni-npu with these codes)
# quick: only the 24 teacher replies and the text KLD
cfg=$1; codes=$2; quick=$3
cd ~/omni-tests
PY=~/venv-lfm3/bin/python; PORT=8099
sed -e "s#^RKNPU_W4_CODES=.*#RKNPU_W4_CODES=/home/pi/omni-tests/$codes#" omni-npu.env > $cfg.env
grep -v "^LFM3A_FINISH_SPEECH" $cfg.env > ${cfg}0.env
echo "== 24 teacher replies and the failing reply (guard off)"
./loc5.sh ${cfg}0 | head -3 | tail -1
LFM3A_TRACE_IN=$PWD/hunt/trace-s3-q4.txt ./one.sh ${cfg}0 rpl4-${cfg}0 3 4 > /dev/null; /bin/rm -f hunt/rpl4-${cfg}0-s3-q4-t1.wav
echo "failing reply: $(grep txtlog hunt/rpl4-${cfg}0-s3.eos | tail -1 | cut -c1-140)"
echo "== text KLD"; ./kld.sh $cfg
[ -n "$quick" ] && exit 0
echo "== agent test (guard on)"
./agent.sh $cfg > agent-$cfg.log 2>&1; /bin/rm -f rt-$cfg-*.wav
grep -E "tool-call score|FAIL|realtime" agent-$cfg.log | cut -c1-230
echo "== seeded realtime runs, guard off"
for seed in 1 2 3 4 5 6; do
  LFM3A_EOS_LOG=1 ./serve.sh ${cfg}0 --seed $seed > /dev/null || exit 1
  for q in q/q*.wav; do n=$(basename $q .wav); $PY rt2.py $PORT hunt/${cfg}0-s$seed-$n $q; done > hunt/${cfg}0-s$seed.txt 2>&1
  echo "-- one conversation" >> hunt/${cfg}0-s$seed.txt
  $PY rt2.py $PORT hunt/${cfg}0-s$seed-conv q/q*.wav >> hunt/${cfg}0-s$seed.txt 2>&1
  kill $(cat server.pid); sleep 4
  grep -E "eoslog|txtlog" server-${cfg}0.log > hunt/${cfg}0-s$seed.eos
  /bin/rm -f hunt/${cfg}0-s$seed-*.wav
  echo "seed $seed: turns $(grep -c '^\[turn' hunt/${cfg}0-s$seed.txt), end frames $(grep -c 'eoslog.* eos 1' hunt/${cfg}0-s$seed.eos), TEXT_END $(grep -c 'TEXT_END' hunt/${cfg}0-s$seed.eos), IM_END in a speech block $(grep -c 'IM_END' hunt/${cfg}0-s$seed.eos), highest im_end at a text slot $(grep txtlog hunt/${cfg}0-s$seed.eos | awk '{if ($13+0 > m) m = $13+0} END {print m}')"
done
echo "== rteval (guard on)"
./rteval.sh $cfg > rteval-$cfg.log 2>&1; /bin/rm -f rt/$cfg-*.wav
grep -o "audio [0-9.]*s, [0-9.]*x real time, worst lag [+0-9-]* ms, late chunks [0-9]*" rteval-$cfg.log
$PY rtscore.py rteval-$cfg.log | tail -1
