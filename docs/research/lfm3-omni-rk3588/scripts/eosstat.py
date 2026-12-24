#!/usr/bin/env python3
"""Reads eoslog lines: per reply, frames, where it ended, and the end-code probabilities on the frames before."""
import sys, re, math
for path in sys.argv[1:]:
    replies, cur = [], []
    for line in open(path):
        m = re.match(r"eoslog pos (\d+) mode (\d+) text_done (\d+) slots (\d+) frames (\d+) eos (\d) n_got (\d+) pmax (\S+) hazard1 (\S+) \|(.*)", line)
        if not m: continue
        d = dict(pos=int(m[1]), mode=int(m[2]), td=int(m[3]), frames=int(m[5]), eos=int(m[6]), n_got=int(m[7]), pmax=float(m[8]), hz=float(m[9]), detail=m[10])
        cur.append(d)
        if d["eos"]:
            replies.append(cur); cur = []
    if cur: replies.append(cur)
    print(f"== {path}: {len(replies)} replies")
    for i, r in enumerate(replies):
        body = r[:-1] if r[-1]["eos"] else r
        end = r[-1]
        surv = math.exp(sum(math.log1p(-min(f["hz"], 0.999999)) for f in body))
        big = sum(f["hz"] > 1e-3 for f in body)
        last5 = " ".join(f"{f['hz']:.0e}" for f in body[-5:])
        print(f"  reply {i+1}: {len(body)} frames, end text_done={end['td']} eos={end['eos']} n_got={end['n_got']} pmax={end['pmax']:.2e}; "
              f"body: P(no stray end)={surv:.3f}, frames with hazard>1e-3: {big}, max {max((f['hz'] for f in body), default=0):.1e}; last5 {last5}")
        if end["eos"]: print("     end frame:", end["detail"])
