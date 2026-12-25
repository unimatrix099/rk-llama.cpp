#!/bin/bash
# mixed codes: agent test (guard on), then seeded realtime runs with the guard off
cd ~/omni-tests
./agent.sh omni-npu-gmix > agent-gmix.log 2>&1
/bin/rm -f rt-omni-npu-gmix-*.wav
grep -v "^LFM3A_FINISH_SPEECH" omni-npu-gmix.env > omni-npu-gmix0.env
O=~/omni-tests; PY=~/venv-lfm3/bin/python; PORT=8099
for seed in 1 2 3 4 5 6; do
  LFM3A_EOS_LOG=1 ./serve.sh omni-npu-gmix0 --seed $seed > /dev/null || exit 1
  for q in q/q*.wav; do n=$(basename $q .wav); $PY rt2.py $PORT hunt/gmix0-s$seed-$n $q; done > hunt/gmix0-s$seed.txt 2>&1
  echo "-- one conversation" >> hunt/gmix0-s$seed.txt
  $PY rt2.py $PORT hunt/gmix0-s$seed-conv q/q*.wav >> hunt/gmix0-s$seed.txt 2>&1
  kill $(cat server.pid); sleep 4
  grep -E "eoslog|txtlog" server-omni-npu-gmix0.log > hunt/gmix0-s$seed.eos
  /bin/rm -f hunt/gmix0-s$seed-*.wav
  echo "seed $seed: turns $(grep -c '^\[turn' hunt/gmix0-s$seed.txt), end frames $(grep -c 'eoslog.* eos 1' hunt/gmix0-s$seed.eos), TEXT_END $(grep -c 'TEXT_END' hunt/gmix0-s$seed.eos), IM_END in a speech block $(grep -c 'IM_END' hunt/gmix0-s$seed.eos), highest im_end at a text slot $(grep txtlog hunt/gmix0-s$seed.eos | awk '{if ($13+0 > m) m = $13+0} END {print m}')"
done
touch gmix-check.done
