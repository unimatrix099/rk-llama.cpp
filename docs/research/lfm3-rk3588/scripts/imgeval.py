#!/usr/bin/env python3
"""Runs the image set against a llama-server. Usage: imgeval.py <set.json> <port> <label> <out.json>"""
import base64, json, sys, time, urllib.request

SET, PORT, LABEL, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
items = json.load(open(SET))
res = []
for it in items:
    mime = "image/png" if it["file"].endswith(".png") else "image/jpeg"
    url = f"data:{mime};base64," + base64.b64encode(open(it["file"], "rb").read()).decode()
    body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                      {"type": "text", "text": it["question"]}]}],
            "temperature": 0, "max_tokens": 64, "cache_prompt": False}
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                             json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
        txt = (r["choices"][0]["message"].get("content") or "").strip()
        t = r.get("timings", {})
    except Exception as e:
        txt, t = f"ERROR {e}", {}
    wall = time.time() - t0
    norm = txt.lower().replace(" ", "")
    ok = any(a.replace(" ", "") in norm for a in it["answers"])
    res.append({"label": LABEL, "kind": it["kind"], "file": it["file"].rsplit("/", 1)[-1], "ok": ok, "wall_s": round(wall, 2),
                "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"), "gen_n": t.get("predicted_n"), "answer": txt[:200],
                "expected": it["answers"]})
    print(f"[{LABEL}] {'OK  ' if ok else 'MISS'} {it['kind']:5s} {res[-1]['file']:16s} {wall:6.2f}s  -> {txt[:80]!r}  (want {it['answers'][0]!r})", flush=True)

kinds = sorted({r["kind"] for r in res})
summ = {k: f"{sum(r['ok'] for r in res if r['kind'] == k)}/{sum(1 for r in res if r['kind'] == k)}" for k in kinds}
tot = sum(r["ok"] for r in res)
walls = sorted(r["wall_s"] for r in res)
print(f"[{LABEL}] SCORE {tot}/{len(res)} {summ} | median {walls[len(walls)//2]:.2f}s per image, mean {sum(walls)/len(walls):.2f}s", flush=True)
json.dump(res, open(OUT, "w"), indent=1)
