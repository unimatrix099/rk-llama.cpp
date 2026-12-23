#!/bin/bash
# Text-versus-audio check of Haru-4B: every question in tests/e2e is answered with each configuration and seed, the
# answer's audio is transcribed by qwen3-asr-0.6b, and the word error rate of the transcript against the text the model
# wrote beside its audio is printed for each configuration. A configuration is "cpu" or the name of a NAME.env file.
# usage: CFGS="cpu npu2" SEEDS="1 2" QS="q1 q2 q3 q4" ./e2e2.sh
cd ~/haru
ulimit -n 65536
S=./speech.cpp/build/speech
M=models/Haru-4B-Q8_0.gguf
OUT=tests/e2e/results-${TAG:-x}.tsv
: > $OUT
for cfg in ${CFGS:-cpu npu2}; do
  for q in ${QS:-q1 q2 q3 q4}; do
    for seed in ${SEEDS:-1 2}; do
      tag=$q-$cfg-s$seed
      text=$( ( if [ "$cfg" != cpu ]; then set -a; . ./$cfg.env; set +a; fi
        taskset -c 4-7 $S talk $M --device cpu --threads 4 --language en --name Haru --persona "A friendly, helpful assistant who answers briefly." \
          --seed $seed --max-seconds 120 -o tests/e2e/$tag.wav tests/e2e/$q.wav 2>/dev/null ) | tr '\n' ' ')
      asr=$(SPEECH_RKNPU= taskset -c 4-7 $S asr qwen3-asr-0.6b --device cpu --language en tests/e2e/$tag.wav 2>/dev/null | tail -1)
      printf '%s\t%s\t%s\t%s\t%s\n' "$cfg" "$q" "$seed" "$text" "$asr" >> $OUT
    done
  done
done
python3 - <<'EOF'
import re, collections
def words(s): return re.sub(r"[^a-z0-9' ]", " ", s.lower()).split()
def dist(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[-1]
tot = collections.OrderedDict()
for line in open("tests/e2e/results-" + __import__("os").environ.get("TAG","x") + ".tsv"):
    cfg, q, seed, text, asr = (line.rstrip("\n").split("\t") + [""] * 5)[:5]
    t, a = words(text), words(asr)
    e = dist(t, a)
    s = tot.setdefault(cfg, [0, 0, 0])
    s[0] += e; s[1] += len(t); s[2] += 1
    print("%-9s %s s%s  err %2d/%2d  text: %s | asr: %s" % (cfg, q, seed, e, len(t), text.strip(), asr.strip()))
for cfg, (e, n, runs) in tot.items():
    print("== %-9s runs %d  words %d  WER %.1f%%" % (cfg, runs, n, 100.0 * e / max(n, 1)))
EOF
