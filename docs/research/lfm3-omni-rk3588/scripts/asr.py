#!/usr/bin/env python3
"""Speech recognition check of LFM3-Omni through /v1/chat/completions, with the system prompt of the model card.
The 7 spoken commands of ~/lfm3-tests and the 6 spoken questions of ~/omni-tests/q are transcribed and compared
with what was said. Usage: asr.py <port>"""
import base64, json, os, re, sys, urllib.request

PORT = int(sys.argv[1])
H = os.path.expanduser("~")
sys.path.insert(0, f"{H}/lfm3-tests")
from lfm3test import COMMANDS

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "x x twenty thirty forty fifty sixty seventy eighty ninety".split()
def num(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + (" " + ONES[n % 10] if n % 10 else "")
    if n < 1000: return ONES[n // 100] + " hundred" + (" " + num(n % 100) if n % 100 else "")
    return str(n)
def words(s):
    s = re.sub(r"\d+", lambda m: num(int(m.group())), s.lower()).replace("hundred and", "hundred").replace("favourite", "favorite")
    return re.sub(r"[^a-z0-9' ]", " ", s).split()
def dist(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[-1]

items = [(f"{H}/lfm3-tests/cmd{i}-female.wav", c[0]) for i, c in enumerate(COMMANDS)]
items += [(f"{H}/omni-tests/q/q{i}.wav", t.strip()) for i, t in enumerate(open(f"{H}/omni-tests/questions.txt"), 1)]
E = N = 0
for path, said in items:
    body = {"messages": [{"role": "system", "content": "Perform ASR in English."},
                         {"role": "user", "content": [{"type": "input_audio", "input_audio": {
                             "data": base64.b64encode(open(path, "rb").read()).decode(), "format": "wav"}}]}],
            "temperature": 0, "max_tokens": 100}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=600).read())
    ch = r["choices"][0]
    text = (ch["message"].get("content") or "").strip()
    e = dist(words(said), words(text)); E += e; N += len(words(said))
    print(f"[asr] {os.path.basename(path):16s} err {e:2d}/{len(words(said)):2d} finish={ch.get('finish_reason')} tokens={r.get('usage', {}).get('completion_tokens')} -> {text!r}", flush=True)
print(f"== ASR word errors {E}/{N} = {100.0 * E / N:.1f}%")
