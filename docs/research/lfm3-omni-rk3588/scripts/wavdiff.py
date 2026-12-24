#!/usr/bin/env python3
"""Compares two wav files sample by sample: length, signal-to-difference ratio (dB), largest difference.
usage: wavdiff.py a.wav b.wav"""
import sys, wave, array, math
def rd(p):
    w = wave.open(p); a = array.array('h'); a.frombytes(w.readframes(w.getnframes())); return a
a, b = rd(sys.argv[1]), rd(sys.argv[2])
n = min(len(a), len(b))
sig = sum(x * x for x in a[:n]) / n
dif = sum((x - y) ** 2 for x, y in zip(a[:n], b[:n])) / n
mx = max(abs(x - y) for x, y in zip(a[:n], b[:n]))
print(f"samples {len(a)} / {len(b)}  ratio {10 * math.log10(sig / dif) if dif else float('inf'):.1f} dB  largest difference {mx} of 32768")
