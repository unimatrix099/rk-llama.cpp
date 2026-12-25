#!/usr/bin/env python3
"""usage: evalstat.py <tag> <record cfg> <replay cfgs...>
The replies recorded by replay.sh on <record cfg> (the teacher), replayed on each configuration: how often the
configuration's own first choice differs from the teacher's text token, the mean -log p of the teacher's tokens,
and the probability of <|im_end|> at the slot where the teacher ended the text."""
import sys, glob, re, os, math
tag, rec, cfgs = sys.argv[1], sys.argv[2], sys.argv[3:]
def rows(path):
    out = []
    for l in open(path):
        if l.startswith("txtlog"):
            f = l.split()
            out.append(dict(tok=int(f[6]), p=float(f[8]), te=float(f[10]), ie=float(f[12]), top=int(f[14])))
    return out
recs = sorted(glob.glob(f"hunt/{tag}-rec*-{rec}-s*.eos"))
for cfg in [None] + cfgs:
    n = slots = diff = 0; nll = 0.0; ies = []; flips = 0
    for path in recs:
        m = re.search(rf"{tag}-rec(\d+)-{rec}-s(\d+)", path); q, seed = m[1], m[2]
        p = path if cfg is None else f"hunt/{tag}-rpl{q}-{cfg}-s{seed}.eos"
        if not os.path.exists(p): continue
        r = rows(p)
        if not r: continue
        n += 1; slots += len(r)
        diff += sum(x["top"] != x["tok"] for x in r)
        nll += sum(-math.log(max(x["p"], 1e-30)) for x in r)
        end = r[-1]; ies.append(end["ie"]); flips += end["ie"] > end["te"]
    if n:
        print(f"{cfg or rec + ' (teacher)':24s} replies {n:3d} text slots {slots:5d} | first choice differs {diff:4d} ({100*diff/slots:.2f}%) | "
              f"-log p {nll/slots:.4f} | <|im_end|> at the end of text: mean {sum(ies)/n:.4f} max {max(ies):.3f}, above <|text_end|> in {flips}")
