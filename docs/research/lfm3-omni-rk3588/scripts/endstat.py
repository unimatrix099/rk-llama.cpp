#!/usr/bin/env python3
"""usage: endstat.py <tag> <record cfg> <replay cfgs...>: the end-of-text decision of every recorded reply per configuration"""
import sys, glob, re, os
tag, rec, cfgs = sys.argv[1], sys.argv[2], sys.argv[3:]
def rows(path):
    out = []
    for l in open(path):
        if l.startswith("txtlog"):
            f = l.split()
            out.append(dict(pos=int(f[2]), tok=int(f[6]), te=float(f[10]), ie=float(f[12]), top=int(f[14]), end=f[15] if len(f) > 15 else ""))
    return out
for path in sorted(glob.glob(f"hunt/{tag}-rec*-{rec}-s*.eos")):
    m = re.search(rf"{tag}-rec(\d+)-{rec}-s(\d+)", path); q, seed = m[1], m[2]
    print(f"seed {seed} q{q}")
    for cfg in [None] + cfgs:
        p = path if cfg is None else f"hunt/{tag}-rpl{q}-{cfg}-s{seed}.eos"
        if not os.path.exists(p): continue
        r = rows(p)
        if not r: continue
        end, body = r[-1], r[:-1]
        worst = max(body, key=lambda x: x["ie"])
        print(f"  {cfg or rec + ' (recorded)':22s} end {end['end'] or '-':8s} text_end {end['te']:.3f} im_end {end['ie']:.3f} | "
              f"highest im_end before the end {worst['ie']:.3f} (text_end {worst['te']:.3f}) | text slots {len(r)}")
