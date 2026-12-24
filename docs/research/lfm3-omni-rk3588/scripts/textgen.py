#!/usr/bin/env python3
"""Text generation check against a running llama-server: fixed prompts, greedy and sampled (fixed seed).
Prints tokens/s and a hash of each output, so two configurations can be compared. usage: textgen.py <port>"""
import sys, json, hashlib, urllib.request
port = sys.argv[1]
PROMPTS = ["Explain in a few sentences why the sky is blue.", "Write a short story about a robot that learns to paint.",
           "List five tips for staying healthy during winter."]
def gen(prompt, temp, seed):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 160, "temperature": temp, "seed": seed, "cache_prompt": False}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))
tps = []
for temp in (0.0, 0.8):
    for p in PROMPTS:
        d = gen(p, temp, 7)
        t = d["choices"][0]["message"]["content"]; tm = d.get("timings", {})
        tps.append(tm.get("predicted_per_second", 0))
        print(f"temp {temp} tokens {d['usage']['completion_tokens']:3d} {tm.get('predicted_per_second', 0):6.2f} t/s  {hashlib.md5(t.encode()).hexdigest()[:8]}  {t[:60]!r}")
print(f"mean {sum(tps) / len(tps):.2f} t/s = {1000 * len(tps) / sum(tps):.1f} ms per token")
