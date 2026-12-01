#!/usr/bin/env bash
# Offload census: which weights' MUL_MATs (and which fused ops) the RKNPU2 backend accepts for a model.
# Runs on the board. Usage: offload-census.sh <model.gguf> <expected-list> [extra llama-perplexity args]
#   expected list: one line per weight class (name fragments between "blk.N." and ".weight", or "output"),
#   space-separated, and optionally a line "ops: RMS_NORM ROPE ..." of non-MUL_MAT ops that must be accepted
#   (OP>=N: at least N times, for a census where a partial fallback still leaves some accepts).
#   Every weight class must be accepted in every layer that has it; exits 1 otherwise.
# Environment: RK_DIR (checkout, default ~/rk-llama.cpp-lfm3); RKNPU_* variables pass through.
set -uo pipefail
M=$1; EXP=$2; shift 2
RK=${RK_DIR:-$HOME/rk-llama.cpp-lfm3}
W=${WIKI:-$HOME/wikitext-2-raw/wiki.test.raw}
LOG=$(mktemp /tmp/census.XXXXXX)
ulimit -n 65536
RKNPU_DEBUG_OPS=1 taskset -c 4-7 "$RK/build/bin/llama-perplexity" -m "$M" -f "$W" -c 512 --chunks 1 -t 4 -v "$@" > "$LOG" 2>&1   # -v: the rknpu-dbg lines are logged at a level llama prints only when verbose
rc=$?
[ $rc -eq 0 ] || { echo "llama-perplexity failed (rc=$rc):"; tail -5 "$LOG"; rm -f "$LOG"; exit 1; }
"${PY:-$HOME/venv-convert/bin/python}" - "$M" "$EXP" "$LOG" <<'PY'
import re, sys, collections
model, exp, log = sys.argv[1:4]
text = open(log, errors="replace").read()
acc = set(re.findall(r"rknpu-dbg accept (\S+)", text))
ops = collections.Counter(re.findall(r"rknpu-dbg op (\S+)", text))
# which weights the model has: from the loader's tensor list is not printed, so use the accepted names plus gguf
try:
    sys.path.insert(0, __import__("os").path.expanduser("~/llama.cpp-upstream/gguf-py"))
    import gguf
    names = [t.name for t in gguf.GGUFReader(model).tensors]
except Exception as e:
    print("note: gguf reader unavailable (%s); checking accepted names only" % e); names = sorted(acc)
want, want_ops = [], []
for line in open(exp):
    line = line.split("#")[0].strip()
    if not line: continue
    if line.startswith("ops:"): want_ops += line[4:].split()
    else: want += line.split()
bad = 0
def cls(n):
    m = re.match(r"(?:v\.)?blk\.\d+\.(.+)\.weight$", n)
    return m.group(1) if m else n.replace(".weight", "")
have = collections.defaultdict(list)
for n in names:
    if n.endswith(".weight"): have[cls(n)].append(n)
have["output"] = [n for n in names if n in ("output.weight", "token_embd.weight")][:1] or ["output.weight"]
for w in want:
    tensors = have.get(w, [])
    if w == "output":
        ok = bool(acc & {"output.weight", "token_embd.weight"}); n_ok = int(ok); tensors = tensors[:1]
    else:
        n_ok = sum(1 for t in tensors if t in acc)
    print(f"{w:22s} accepted {n_ok}/{len(tensors)}")
    bad += (n_ok != len(tensors) or len(tensors) == 0)
others = sorted({cls(n) for n in acc} - set(want))
if others: print("also accepted:", " ".join(others))
missing = sorted({cls(n) for n in names if n.endswith(".weight") and "blk" in n} - {cls(n) for n in acc} - set(want))
if missing: print("not on NPU (not asserted):", " ".join(missing))
print("ops accepted:", " ".join(f"{k}x{v}" for k, v in sorted(ops.items())) or "none")
for o in want_ops:   # "OP" must be accepted at least once, "OP>=N" at least N times
    name, _, least = o.partition(">=")
    least = int(least) if least else 1
    print(f"op {name:19s} accepted {ops.get(name, 0)}x (need >= {least})"); bad += ops.get(name, 0) < least
print("CENSUS", "PASS" if bad == 0 else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
PY
rc=$?; rm -f "$LOG"; exit $rc
