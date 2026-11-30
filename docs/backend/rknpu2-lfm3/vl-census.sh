#!/usr/bin/env bash
# Vision-tower offload census: encodes one image with the mmproj on the RKNPU device (-mmdev RKNPU) and checks that
# every 2D Q8_0/F16 weight of the mmproj (v.blk.*, mm.*) was accepted on the NPU, that encoding finished, and that
# the model answered. Runs on the board.
# Usage: vl-census.sh <model.gguf> <mmproj.gguf> <image> [extra llama-mtmd-cli args]
# Environment: RK_DIR (checkout, default ~/rk-llama.cpp-lfm3); RKNPU_* variables pass through.
set -uo pipefail
M=$1; P=$2; IMG=$3; shift 3
RK=${RK_DIR:-$HOME/rk-llama.cpp-lfm3}
LOG=$(mktemp /tmp/vlcensus.XXXXXX)
ulimit -n 65536
RKNPU_DEBUG_OPS=1 taskset -c 4-7 "$RK/build/bin/llama-mtmd-cli" -t 4 -m "$M" --mmproj "$P" -mmdev RKNPU \
    --image "$IMG" -p "What is in this image? Answer in one sentence." -n 32 --temp 0 -v "$@" > "$LOG" 2>&1
rc=$?
[ $rc -eq 0 ] || { echo "llama-mtmd-cli failed (rc=$rc):"; grep -m3 -E "ASSERT|error" "$LOG"; rm -f "$LOG"; echo "VL CENSUS FAIL"; exit 1; }
"${PY:-$HOME/venv-convert/bin/python}" - "$P" "$LOG" <<'PY'
import re, sys, os
proj, log = sys.argv[1:3]
sys.path.insert(0, os.path.expanduser("~/llama.cpp-upstream/gguf-py"))
import gguf
text = open(log, errors="replace").read()
acc = set(re.findall(r"rknpu-dbg accept (\S+)", text))
want = sorted(t.name for t in gguf.GGUFReader(proj).tensors
              if len(t.shape) == 2 and t.tensor_type.name in ("Q8_0", "Q4_0", "F16"))
miss = [n for n in want if n not in acc]
blocks = {m.group(1) for n in acc for m in [re.match(r"v\.blk\.(\d+)\.", n)] if m}
backend = re.search(r"mtmd_backends: using (\S+) backend", text)
enc = re.search(r"encoding done in (\d+) ms", text)
print(f"mmproj backend: {backend.group(1) if backend else '?'}; encode {enc.group(1) if enc else '?'} ms")
print(f"vision weights accepted: {len(want) - len(miss)}/{len(want)} (v.blk blocks: {len(blocks)}; mm: {sorted(n for n in acc if n.startswith('mm.'))})")
for n in miss[:10]: print("  NOT on NPU:", n)
ok = not miss and backend and backend.group(1) == "RKNPU" and enc
print("VL CENSUS", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
rc=$?
rm -f "$LOG"; exit $rc
