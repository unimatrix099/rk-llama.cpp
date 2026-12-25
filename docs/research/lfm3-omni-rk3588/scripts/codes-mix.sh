#!/bin/bash
# Mixed GPTQ codes: a folder of links, the codes made from the Q4_0 file (w4-gptq-q4) for the feed-forward weights of
# layers 6-11 and the codes made from the Q8_0 file (w4-gptq) for the rest. Use it with omni-npu-gmix.env.
cd ~/omni-tests
mkdir -p w4-gptq-mix
for f in w4-gptq/*; do
  b=$(basename $f)
  case $b in
    blk.6.ffn_*|blk.7.ffn_*|blk.8.ffn_*|blk.9.ffn_*|blk.10.ffn_*|blk.11.ffn_*) ln -sf $PWD/w4-gptq-q4/$b w4-gptq-mix/$b ;;
    *) ln -sf $PWD/$f w4-gptq-mix/$b ;;
  esac
done
ls w4-gptq-mix | wc -l
