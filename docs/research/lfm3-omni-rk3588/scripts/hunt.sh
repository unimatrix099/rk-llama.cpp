#!/bin/bash
# usage: hunt.sh <cfg> <tag> <seed>...   realtime replies with the end-code log, one server per seed
cfg=$1; tag=$2; shift 2
O=~/omni-tests; PY=~/venv-lfm3/bin/python; PORT=8099
mkdir -p $O/hunt; cd $O
for seed in "$@"; do
  LFM3A_EOS_LOG=1 $O/serve.sh $cfg --seed $seed || exit 1
  for q in q/q*.wav; do n=$(basename $q .wav); $PY rt2.py $PORT hunt/$tag-s$seed-$n $q; done > hunt/$tag-s$seed.txt 2>&1
  echo "-- one conversation" >> hunt/$tag-s$seed.txt
  $PY rt2.py $PORT hunt/$tag-s$seed-conv q/q*.wav >> hunt/$tag-s$seed.txt 2>&1
  kill $(cat $O/server.pid); sleep 4
  grep eoslog server-$cfg.log > hunt/$tag-s$seed.eos
  echo "seed $seed: $(grep -c 'eos 1' hunt/$tag-s$seed.eos) end frames, $(grep -c 'text_done 0.* eos 1' hunt/$tag-s$seed.eos) before text_done"
done
touch hunt/$tag.done
