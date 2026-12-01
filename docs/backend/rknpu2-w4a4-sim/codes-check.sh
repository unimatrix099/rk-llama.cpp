#!/usr/bin/env bash
# KLD of LFM3-1.7B QAD-Q4_0 on the NPU's W4A4 path with precomputed weight codes (RKNPU_W4_CODES), against
# the CPU Q8_0 logits (wikitext-2 test, c512 x 8 chunks; docs/research/lfm3-rk3588/w4a4-accuracy.md section 1).
# Run on the board from the repo root:
#   bash docs/backend/rknpu2-w4a4-sim/codes-check.sh <codes dir> <expect>
# expect: same     KLD equals today's W4A4 value 0.704371 (6 decimals): the codes reproduce the backend's own rounding
#         broken   KLD > 5: the codes were loaded (used with all-zero codes)
#         <number> KLD <= number
# Prints "KLD <v>" and the backend's codes log lines; exits 0 when the expectation holds.
set -uo pipefail
D=$1; X=$2
ulimit -n 65536
M=${MODEL:-$HOME/models/lfm3/LFM3-1.7B-QAD-Q4_0.gguf}
R=${REF:-$HOME/bench-logs/2026-12-01-w4a4/ref-q8-cpu-8ch.bin}
BIN=${BIN:-$PWD/build/bin}
L=$(mktemp /tmp/codes-check.XXXXXX)
RKNPU_W4_CODES=$D taskset -c 4-7 $BIN/llama-perplexity -m "$M" -f $HOME/wikitext-2-raw/wiki.test.raw -c 512 --chunks 8 -t 4 \
    --kl-divergence-base "$R" --kl-divergence > "$L" 2>&1
K=$(grep -E '^Mean +KLD' "$L" | grep -oE '[0-9]+\.[0-9]+' | head -1)
grep -E "W4 codes" "$L" | sort | uniq -c | head -20
rm -f "$L"
echo "KLD ${K:-none}"
[ -n "$K" ] || exit 1
case $X in
  same)   [ "$(printf '%.6f' "$K")" = "0.704371" ] ;;
  broken) python3 -c "import sys; sys.exit(0 if $K > 5 else 1)" ;;
  *)      python3 -c "import sys; sys.exit(0 if $K <= $X else 1)" ;;
esac
