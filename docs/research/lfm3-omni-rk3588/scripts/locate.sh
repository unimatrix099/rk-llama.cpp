#!/bin/bash
# Replays the reply that stopped early (hunt/trace-s3-q4.txt, recorded on omni-npu) with a part of the backbone
# moved from the NPU to the CPU, and prints the end-of-text decision.
# usage: locate.sh <label> <pipeline> <layers> [<kinds>]
#   pipeline: CPU (the weight computes on the CPU from the Q4_0 file) or an NPU pipeline such as W8A8_STANDARD
#   layers:   "0-5", "all", or a list "3 7 12"
#   kinds:    name parts inside a layer, default "" (the whole layer); e.g. "ffn_" or "attn_ shortconv"
label=$1; pipe=$2; layers=$3; kinds=${4:-""}
cd ~/omni-tests
case "$layers" in
  all) layers=$(seq 0 23) ;;
  *-*) layers=$(seq ${layers%-*} ${layers#*-}) ;;
esac
spec=
for l in $layers; do
  if [ -z "$kinds" ]; then spec="$spec,blk.$l.=$pipe"; else for k in $kinds; do spec="$spec,blk.$l.$k=$pipe"; done; fi
done
# the entries of the audio and vision side come first: the first match wins, and "a.blk.3." contains "blk.3."
grep -v -e "^RKNPU_NAME_PIPELINES" -e "^LFM3A_FINISH_SPEECH" omni-npu.env > omni-npu-loc.env
echo "RKNPU_NAME_PIPELINES=\"a.gen=W8A8_STANDARD,a.blk=W8A8_STANDARD,a.pre=W8A8_STANDARD,v.blk=W8A8_STANDARD,mm.=W8A8_STANDARD$spec\"" >> omni-npu-loc.env
[ -n "$LOC_ENV" ] && echo "$LOC_ENV" >> omni-npu-loc.env
LFM3A_TRACE_IN=$PWD/hunt/trace-s3-q4.txt ./one.sh omni-npu-loc loc-$label 3 4 > /dev/null
/bin/rm -f hunt/loc-$label-s3-q4-t1.wav
grep txtlog hunt/loc-$label-s3.eos | tail -1 | awk -v l="$label" '{printf "%-22s pos %s text_end %.3f im_end %.3f top %s\n", l, $3, $11, $13, $15}' | tee -a loc-results.txt
