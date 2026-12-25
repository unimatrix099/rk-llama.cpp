#!/bin/bash
# The GPTQ codes of the omni-npu configurations: a folder of links (~/omni-tests/w4-gptq-mix). The feed-forward
# weights of layers 8-11 take the codes made from the Q4_0 file (w4-gptq-q4), all other weights the codes made from
# the Q8_0 file (w4-gptq). usage: codes-mix.sh [<folder> <regex on the file name>]   for another mix
cd ~/omni-tests
d=${1:-w4-gptq-mix}; re=${2:-'blk\.(8|9|10|11)\.ffn_'}
/bin/rm -rf $d; mkdir -p $d
n=0
for f in w4-gptq/*; do
  b=$(basename $f)
  if echo "$b" | grep -Eq "$re"; then ln -sf $PWD/w4-gptq-q4/$b $d/$b; n=$((n+1)); else ln -sf $PWD/$f $d/$b; fi
done
echo "$d: $(ls $d | wc -l) files, $n from w4-gptq-q4"
