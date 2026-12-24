#!/bin/bash
# usage: replay.sh <tag> "<seeds>" "<questions>" <record cfg> <replay cfgs...>
tag=$1; seeds=$2; qs=$3; rec=$4; shift 4
cd ~/omni-tests
for seed in $seeds; do for q in $qs; do
  t=$PWD/hunt/$tag-trace-s$seed-q$q.txt
  LFM3A_TRACE_OUT=$t ./one.sh $rec $tag-rec$q-$rec $seed $q > /dev/null
  for cfg in "$@"; do
    LFM3A_TRACE_IN=$t ./one.sh $cfg $tag-rpl$q-$cfg $seed $q > /dev/null
    grep -q "out of step" server-$cfg.log && echo "OUT OF STEP $seed $q $cfg"
  done
  echo "done seed $seed q $q"
done; done
touch hunt/$tag.done
