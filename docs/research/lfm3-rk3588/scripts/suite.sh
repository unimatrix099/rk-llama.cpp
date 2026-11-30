#!/usr/bin/env bash
# LFM3 vs Gemma-4 E4B comparison on the RK3588 (Orange Pi 5 Ultra).
# Mirrors docs/backend/rknpu2-production-tests/prodtest.sh (pp / tg / server / ppl) and adds
# tokenizer-independent accuracy tasks and an image set. Usage: STAGES="..." suite.sh
set -u
ulimit -n 65536
OUT=${OUT:-$HOME/bench-logs/2026-11-29-lfm3}; mkdir -p "$OUT"
UP=$HOME/llama.cpp-upstream/build/bin          # upstream llama.cpp, CPU
FK=$HOME/rk-llama.cpp-rebase/build/bin         # RKNPU2 fork (production Gemma)
L=$HOME/models/lfm3
LFM=$L/LFM3-1.7B-QAD-Q4_0.gguf
LFM8=$L/LFM3-1.7B-Q8_0.gguf
VL=$L/LFM3-VL-2B-QAD-Q4_0.gguf
VLP=$L/mmproj-LFM3-VL-2B-Q8_0.gguf
GEM=$HOME/models/gemma-4-E4B-it-Q4_0-ggmlorg.gguf
GEMP=$HOME/models/mmproj-gemma-4-E4B-it-Q8_0.gguf
D=$HOME/eval-data
W=$HOME/wikitext-2-raw/wiki.test.raw
PIN="taskset -c 4-7"
PY=$HOME/venv-lfm3/bin/python
T=$HOME/lfm3-tests
log() { echo "[$(date +%T)] $*" | tee -a "$OUT/progress.txt"; }
STAGES=${STAGES:-"dl pp tg server ppl kld tasks-lfm tasks-vl images tasks-gemma-npu tasks-gemma-cpu"}
has() { [[ " $STAGES " == *" $1 "* ]]; }

# 0. downloads
if has dl; then
  mkdir -p $D; cd $D
  H=https://huggingface.co
  [ -s $GEMP ] || curl -sL --retry 3 -o $GEMP $H/ggml-org/gemma-4-E4B-it-GGUF/resolve/main/mmproj-gemma-4-E4B-it-Q8_0.gguf
  [ -s $LFM8 ] || curl -sL --retry 3 -o $LFM8 $H/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-Q8_0.gguf
  for f in arc-challenge-validation.bin arc-easy-validation.bin mmlu-validation.bin truthful-qa-validation.bin; do
    [ -s $f ] || curl -sL --retry 3 -o $f $H/datasets/ikawrakow/validation-datasets-for-llama.cpp/resolve/main/$f; done
  [ -s hellaswag_val_full.txt ] || curl -sL --retry 3 -o hellaswag_val_full.txt https://raw.githubusercontent.com/klosax/hellaswag_text_data/main/hellaswag_val_full.txt
  [ -s winogrande-debiased-eval.csv ] || curl -sL --retry 3 -o winogrande-debiased-eval.csv $H/datasets/ikawrakow/winogrande-eval-for-llama.cpp/resolve/main/winogrande-debiased-eval.csv
  ls -la $D $GEMP $LFM8 >> "$OUT/progress.txt"; log "dl done"; cd $HOME
fi

# 1. prefill speed vs prompt size (LFM3-1.7B, CPU)
if has pp; then
  for p in 128 512 1024 2048 4096 8192 16384 32768; do
    r=2; [ $p -ge 8192 ] && r=1
    log "lfm pp$p"
    timeout 3600 $PIN $UP/llama-bench -m $LFM -p $p -n 0 -r $r -t 4 -o json > "$OUT/lfm-pp$p.json" 2> "$OUT/lfm-pp$p.err"
    echo "rc=$?" >> "$OUT/lfm-pp$p.err"; sleep 3
  done
fi

# 2. decode speed vs context depth
if has tg; then
  for d in 0 1024 2048 4096 8192 16384 32000; do
    log "lfm tg32 @ depth $d"
    timeout 3600 $PIN $UP/llama-bench -m $LFM -p 0 -n 32 -d $d -r 1 -t 4 -o json > "$OUT/lfm-tg-d$d.json" 2> "$OUT/lfm-tg-d$d.err"
    echo "rc=$?" >> "$OUT/lfm-tg-d$d.err"; sleep 3
  done
fi

# 3. server: long prompts with a needle + summary (same generator and seed as the Gemma production test)
if has server; then
  python3 - "$W" "$OUT" <<'PY'
import sys, json, random
text = open(sys.argv[1], encoding="utf-8").read()
random.seed(7)
for n in (1000, 4000, 8000, 16000, 30000):
    chars = int(n * 3.6)
    start = random.randrange(0, len(text) - chars - 1)
    body = text[start:start + chars]
    code = "".join(random.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(4)) + "-" + str(random.randrange(1000, 9999))
    mid = len(body) // 2
    body = body[:mid] + f"\n\nIMPORTANT NOTE: the secret access code is {code}.\n\n" + body[mid:]
    json.dump({"n": n, "code": code, "text": body}, open(f"{sys.argv[2]}/prompt{n}.json", "w"))
PY
  $PIN $UP/llama-server -m $LFM -t 4 -c 40960 --port 8099 --temp 0 --reasoning off --no-webui > "$OUT/server-lfm.log" 2>&1 &
  SPID=$!
  for i in $(seq 120); do curl -sf localhost:8099/health >/dev/null && break; sleep 1; done
  log "server lfm up"
  python3 - lfm "$OUT" $SPID <<'PY' >> "$OUT/progress.txt" 2>&1
import sys, json, urllib.request, time
label, out, pid = sys.argv[1], sys.argv[2], sys.argv[3]
res = []
for n in (1000, 4000, 8000, 16000, 30000):
    p = json.load(open(f"{out}/prompt{n}.json"))
    for task, q, mt in (("needle", "What is the secret access code mentioned in the text above? Answer with the code only.", 32),
                        ("summary", "Summarize the text above in five bullet points.", 256)):
        body = json.dumps({"messages": [{"role": "user", "content": p["text"] + "\n\n" + q}], "max_tokens": mt, "temperature": 0, "seed": 1, "cache_prompt": False}).encode()
        t0 = time.time()
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:8099/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=7200))
        except Exception as e:
            res.append({"n": n, "task": task, "error": str(e)}); print(label, n, task, "ERROR", e, flush=True); continue
        t = r["timings"]; txt = r["choices"][0]["message"]["content"] or ""
        mem = {}
        for l in open(f"/proc/{pid}/status"):
            if l.startswith(("VmRSS", "VmHWM")): mem[l.split(":")[0]] = int(l.split()[1]) // 1024
        res.append({"n": n, "task": task, "prompt_n": t["prompt_n"], "prompt_tps": t["prompt_per_second"], "gen_n": t["predicted_n"],
                    "gen_tps": t["predicted_per_second"], "wall_s": round(time.time() - t0, 1),
                    "needle_ok": (p["code"] in txt) if task == "needle" else None, "text": txt, "mem_mib": mem})
        print(label, n, task, t["prompt_n"], round(t["prompt_per_second"], 1), round(t["predicted_per_second"], 2), res[-1]["needle_ok"], mem, flush=True)
json.dump(res, open(f"{out}/server-{label}.json", "w"), indent=1)
PY
  kill -INT $SPID; wait $SPID; sleep 5
fi

# 4. perplexity (wikitext-2; not comparable across models with different tokenizers)
if has ppl; then
  for cfg in "512 32" "2048 8" "8192 2"; do
    set -- $cfg
    log "lfm ppl c=$1 chunks=$2"
    timeout 7200 $PIN $UP/llama-perplexity -m $LFM -f $W -c $1 --chunks $2 -t 4 > "$OUT/ppl-lfm-c$1.txt" 2>&1
  done
  log "vl ppl c=512 chunks=32"
  timeout 7200 $PIN $UP/llama-perplexity -m $VL -f $W -c 512 --chunks 32 -t 4 > "$OUT/ppl-vl-c512.txt" 2>&1
fi

# 5. KLD of the QAD-Q4_0 model against Q8_0 (as the Gemma guard: 4 chunks of 512)
if has kld; then
  log "lfm kld base (Q8_0)"
  timeout 7200 $PIN $UP/llama-perplexity -m $LFM8 -f $W -c 512 --chunks 4 -t 4 --kl-divergence-base $OUT/kld-lfm-q8.bin > "$OUT/ppl-lfm-q8-c512.txt" 2>&1
  log "lfm kld QAD-Q4_0 vs Q8_0"
  timeout 7200 $PIN $UP/llama-perplexity -m $LFM -f $W -c 512 --chunks 4 -t 4 --kl-divergence-base $OUT/kld-lfm-q8.bin --kl-divergence > "$OUT/kld-lfm.txt" 2>&1
  rm -f $OUT/kld-lfm-q8.bin
fi

# 6. tokenizer-independent accuracy tasks (log-likelihood scoring, same task subsets for every model)
tasks() { # $1=label $2=bin $3=model, rest: env
  local label=$1 bin=$2 m=$3; shift 3
  local C="-c 2048 -t 4"
  run1() { local name=$1; shift; log "$label $name"; timeout 14400 env "$@" $PIN $bin/llama-perplexity -m $m $C $TASKARGS > "$OUT/task-$label-$name.txt" 2>&1; echo "rc=$?" >> "$OUT/task-$label-$name.txt"; }
  TASKARGS="--hellaswag --hellaswag-tasks 400 -f $D/hellaswag_val_full.txt" run1 hellaswag "$@"
  TASKARGS="--winogrande --winogrande-tasks 500 -f $D/winogrande-debiased-eval.csv" run1 winogrande "$@"
  TASKARGS="--multiple-choice -f $D/arc-challenge-validation.bin" run1 arc-c "$@"
  TASKARGS="--multiple-choice --multiple-choice-tasks 500 -f $D/arc-easy-validation.bin" run1 arc-e "$@"
  TASKARGS="--multiple-choice --multiple-choice-tasks 500 -f $D/mmlu-validation.bin" run1 mmlu "$@"
  TASKARGS="--multiple-choice --multiple-choice-tasks 500 -f $D/truthful-qa-validation.bin" run1 truthfulqa "$@"
}
has tasks-lfm && tasks lfm $UP $LFM X=1
has tasks-vl && tasks vl $UP $VL X=1

# 7. images
if has images; then
  $PY $T/mkimages.py $T/imgset >> "$OUT/progress.txt" 2>&1
  img() { # $1=label $2=bin, rest: server args (env via ENVV)
    local label=$1 bin=$2; shift 2
    log "images $label"
    env $ENVV $PIN $bin/llama-server -t 4 -c 8192 --port 8099 --temp 0 --reasoning off --no-webui "$@" > "$OUT/server-img-$label.log" 2>&1 &
    SPID=$!
    for i in $(seq 180); do curl -sf localhost:8099/health >/dev/null && break; kill -0 $SPID 2>/dev/null || break; sleep 1; done
    if curl -sf localhost:8099/health >/dev/null; then
      $PY $T/imgeval.py $T/imgset/set.json 8099 $label "$OUT/img-$label.json" >> "$OUT/progress.txt" 2>&1
      grep -m1 VmHWM /proc/$SPID/status >> "$OUT/progress.txt"
    else log "server $label failed"; tail -5 "$OUT/server-img-$label.log" >> "$OUT/progress.txt"; fi
    kill -INT $SPID 2>/dev/null; wait $SPID 2>/dev/null; sleep 5
  }
  ENVV="X=1" img vl-full $UP -m $VL --mmproj $VLP
  ENVV="X=1" img vl-256 $UP -m $VL --mmproj $VLP --image-max-tokens 256
  ENVV="X=1" img gemma-npu $FK -m $GEM --mmproj $GEMP
  ENVV="X=1" img gemma-cpu $UP -m $GEM --mmproj $GEMP
fi

has tasks-gemma-npu && tasks gemma-npu $FK $GEM X=1
has tasks-gemma-cpu && tasks gemma-cpu $UP $GEM X=1
log "done"
