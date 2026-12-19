#!/usr/bin/env bash
# Long prompt through the default llama-server (unified KV cache, 4 slots, -c 40960): one ~26k-token
# prompt with a code in the middle, asked back. Run on the board from the repo root:
#   bash docs/backend/rknpu2-lfm3/server-long.sh <model.gguf> [text file]
# Prints SERVER LONG PASS when the server stays up and answers with the code, SERVER LONG FAIL otherwise.
# Guards the attention contexts' IOMMU domain: in domain 0 (RKNPU_FA_DOMAIN=0) this aborted at n_kv ~23k
# with "failed to allocate IOVA" on LFM3-1.7B Q8_0.
set -uo pipefail
M=$1
T=${2:-$HOME/wikitext-2-raw/wiki.test.raw}
BIN=${BIN:-$PWD/build/bin}
PORT=${PORT:-8097}
L=$(mktemp /tmp/server-long.XXXXXX)
ulimit -n 65536
taskset -c 4-7 $BIN/llama-server -m "$M" -t 4 -c 40960 --port $PORT --temp 0 --reasoning off --no-webui > "$L" 2>&1 &
SPID=$!
for i in $(seq 180); do curl -sf localhost:$PORT/health > /dev/null && break; sleep 1; done
python3 - "$T" $PORT <<'PY'
import sys, json, urllib.request
text = open(sys.argv[1], encoding="utf-8").read()
body = text[100000:100000 + 115000]   # ~26k tokens (the domain-0 abort came at ~23k)
code = "QXRM-4821"
body = body[:len(body) // 2] + f"\n\nIMPORTANT NOTE: the secret access code is {code}.\n\n" + body[len(body) // 2:]
req = json.dumps({"messages": [{"role": "user", "content": body + "\n\nWhat is the secret access code mentioned in the text above? Answer with the code only."}],
                  "max_tokens": 32, "temperature": 0, "cache_prompt": False}).encode()
try:
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://localhost:{sys.argv[2]}/v1/chat/completions", req,
                                                                {"Content-Type": "application/json"}), timeout=1800))
    ans = r["choices"][0]["message"]["content"] or ""
    print(f"prompt {r['timings']['prompt_n']} tokens at {r['timings']['prompt_per_second']:.1f} t/s, answer {ans.strip()!r}")
    sys.exit(0 if code in ans else 1)
except Exception as e:
    print("request failed:", e)
    sys.exit(1)
PY
rc=$?
kill -0 $SPID 2> /dev/null || rc=1
kill -INT $SPID 2> /dev/null; wait $SPID 2> /dev/null
[ $rc -eq 0 ] || grep -E "RKNPU2:|GGML_ASSERT|IOVA" "$L" | cut -c1-300
rm -f "$L"
[ $rc -eq 0 ] && echo "SERVER LONG PASS" || echo "SERVER LONG FAIL"
