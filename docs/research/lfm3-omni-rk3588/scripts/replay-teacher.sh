#!/bin/bash
# usage: replay-teacher.sh <cfg...>: the 24 teacher replies replayed on each configuration (skips what exists)
cd ~/omni-tests
for cfg in "$@"; do
  for seed in 1 2 3 4; do for q in 1 2 3 4 5 6; do
    [ -s hunt/tq-rpl$q-$cfg-s$seed.eos ] && continue
    LFM3A_TRACE_IN=$PWD/hunt/tq-trace-s$seed-q$q.txt ./one.sh $cfg tq-rpl$q-$cfg $seed $q > /dev/null
    /bin/rm -f hunt/tq-rpl$q-$cfg-s$seed-q$q-t1.wav
  done; done
done
~/venv-lfm3/bin/python evalstat.py tq q8cpu "$@"
~/venv-lfm3/bin/python perreply.py tq q8cpu "$@"
