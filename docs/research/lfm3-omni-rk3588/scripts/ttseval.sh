#!/bin/bash
# Speech check of LFM3-Omni: every line of texts.txt is spoken with each configuration, the audio is transcribed by
# qwen3-asr-0.6b (CPU), and the word error rate against the text is printed, with the generation speed.
# A configuration is the name of a NAME.env file in ~/omni-tests (env + ARGS="extra llama-tts args" + MODEL=).
# usage: CFGS="cpu npu" SEEDS="1" ./ttseval.sh
ulimit -n 65536
B=${B:-~/rk-llama.cpp-omni/build}
M=~/models/lfm3
O=~/omni-tests
A=~/haru/speech.cpp/build/speech
cd $O
for cfg in ${CFGS:-cpu}; do
  OUT=$O/results-$cfg.tsv; : > $OUT
  for seed in ${SEEDS:-1}; do
    i=0
    while IFS= read -r text; do
      i=$((i+1)); tag=$cfg-t$i-s$seed
      ( ARGS=; MODEL=LFM3-Omni-2B-Q4_0; set -a; . ./$cfg.env; set +a
        taskset -c 4-7 $B/bin/llama-tts -m $M/$MODEL.gguf -mm $M/mmproj-LFM3-Omni-2B-Q8_0.gguf -t 4 -p "$text" -o $O/wav/$tag.wav --seed $seed $ARGS > $O/wav/$tag.log 2>&1 )
      sp=$(grep -o "audio time = [0-9.]*x" wav/$tag.log | grep -o "[0-9.]*x")
      gen=$(grep -o "generation [0-9.]*s" wav/$tag.log | grep -o "[0-9.]*")
      fr=$(grep -o "generated [0-9]* frames" wav/$tag.log | grep -o "[0-9]*")
      asr=$(cd ~/haru && SPEECH_RKNPU= taskset -c 4-7 $A asr qwen3-asr-0.6b --device cpu --language en $O/wav/$tag.wav 2>/dev/null | tail -1)
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$cfg" "$i" "$seed" "$sp" "$fr" "$gen" "$text" "$asr" >> $OUT
    done < $O/texts.txt
  done
done
python3 - ${CFGS:-cpu} <<'PY'
import re, sys, collections
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "x x twenty thirty forty fifty sixty seventy eighty ninety".split()
def num(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + (" " + ONES[n % 10] if n % 10 else "")
    if n < 1000: return ONES[n // 100] + " hundred" + (" " + num(n % 100) if n % 100 else "")
    return str(n)
def words(s):
    # the recognizer writes some numbers as digits and uses US spelling: both sides are normalized the same way
    s = re.sub(r"\d+", lambda m: num(int(m.group())), s.lower()).replace("hundred and", "hundred").replace("favourite", "favorite")
    return re.sub(r"[^a-z0-9' ]", " ", s).split()
def dist(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[-1]
for cfg in sys.argv[1:]:
    E = N = 0; fr = 0; gen = 0.0; runs = 0
    for line in open(f"results-{cfg}.tsv"):
        c, i, seed, sp, f, g, text, asr = (line.rstrip("\n").split("\t") + [""] * 8)[:8]
        t, a = words(text), words(asr); e = dist(t, a); E += e; N += len(t); runs += 1
        try: fr += int(f); gen += float(g)
        except ValueError: pass
        print(f"{cfg:10s} t{i} s{seed} err {e:2d}/{len(t):2d} frames {f:>4s} gen {g:>6s}s | asr: {asr.strip()}")
    rt = fr * 0.08 / gen if gen else 0
    print(f"== {cfg:10s} runs {runs} words {N} WER {100.0*E/max(N,1):.1f}%  frames {fr} in {gen:.1f}s = {fr/max(gen,1e-9):.2f} frames/s = {rt:.2f}x real time (generation only)")
PY
