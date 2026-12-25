#!/usr/bin/env python3
"""usage: perreply.py <tag> <record cfg> <replay cfgs...>: <|im_end|> at the end-of-text slot, per reply and configuration"""
import sys, glob, re, os
tag, rec, cfgs = sys.argv[1], sys.argv[2], sys.argv[3:]
def end(path):
    r = [l.split() for l in open(path) if l.startswith("txtlog")]
    return float(r[-1][12]) if r else None
print("reply  " + " ".join(f"{c[-12:]:>12s}" for c in [rec] + cfgs))
for path in sorted(glob.glob(f"hunt/{tag}-rec*-{rec}-s*.eos")):
    m = re.search(rf"{tag}-rec(\d+)-{rec}-s(\d+)", path); q, seed = m[1], m[2]
    vals = [end(path)] + [end(p) if os.path.exists(p) else None for p in (f"hunt/{tag}-rpl{q}-{c}-s{seed}.eos" for c in cfgs)]
    print(f"s{seed} q{q}  " + " ".join(f"{v:12.4f}" if v is not None else f"{'-':>12s}" for v in vals))
