#!/bin/bash
# usage: one.sh <cfg> <tag> <seed> <question numbers...>   single-question sessions with the logs; env passes through
cfg=$1; tag=$2; seed=$3; shift 3
O=~/omni-tests; PY=~/venv-lfm3/bin/python; PORT=8099
mkdir -p $O/hunt; cd $O
LFM3A_EOS_LOG=1 $O/serve.sh $cfg --seed $seed $EXTRA || exit 1
for n in "$@"; do $PY rt2.py $PORT hunt/$tag-s$seed-q$n q/q$n.wav; done > hunt/$tag-s$seed.txt 2>&1
kill $(cat $O/server.pid); sleep 4
grep -E "eoslog|txtlog" server-$cfg.log > hunt/$tag-s$seed.eos
cut -c1-150 hunt/$tag-s$seed.txt
grep -E "IM_END|TEXT_END| eos 1" hunt/$tag-s$seed.eos | cut -c1-170
