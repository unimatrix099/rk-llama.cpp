#!/usr/bin/env python3
# Paired per-item comparison of two llama-perplexity task logs (--hellaswag or --winogrande) on the same tasks.
# Usage: paired-tasks.py <log A> <log B>
# Prints the accuracy of each run, the items only A / only B got right, and the exact two-sided McNemar p-value.
import re, sys
from math import comb

def per_item(path):
    hs, wg = [], []
    for line in open(path, errors="replace"):
        m = re.match(r"^(\d+)\t([\d.]+)%\t\[", line)          # hellaswag: task, cumulative acc_norm %, CI
        if m:
            hs.append((int(m.group(1)), float(m.group(2))))
            continue
        m = re.match(r"^(\d+)\t[\d.]+\t\s*-?[\d.]+\s+-?[\d.]+\s+(\d)\s+(\d)\s*$", line)  # winogrande: result, answer
        if m:
            wg.append(int(m.group(2)) == int(m.group(3)))
    if wg:
        return wg
    out, prev = [], 0
    for i, acc in hs:
        n = round(acc * i / 100.0)
        out.append(n - prev == 1)
        prev = n
    return out

a, b = per_item(sys.argv[1]), per_item(sys.argv[2])
if len(a) != len(b) or not a:
    sys.exit(f"item count mismatch or empty: {len(a)} vs {len(b)}")
n = len(a)
only_a = sum(x and not y for x, y in zip(a, b))
only_b = sum(y and not x for x, y in zip(a, b))
d = only_a + only_b
k = min(only_a, only_b)
p = min(1.0, 2 * sum(comb(d, i) for i in range(k + 1)) / 2 ** d) if d else 1.0
print(f"items {n}: A {100 * sum(a) / n:.2f}%  B {100 * sum(b) / n:.2f}%  B-A {100 * (sum(b) - sum(a)) / n:+.2f} points")
print(f"only A right {only_a}, only B right {only_b}, McNemar exact p = {p:.2g}")
