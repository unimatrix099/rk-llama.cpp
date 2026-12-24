#!/usr/bin/env python3
"""Scores rteval.sh logs: for every spoken reply, the word differences between the reply's text and the recognizer's
transcript of its audio. Prints the replies that differ and a summary per log. usage: rtscore.py <log> [...]"""
import re, sys
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "x x twenty thirty forty fifty sixty seventy eighty ninety".split()
def num(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + (" " + ONES[n % 10] if n % 10 else "")
    return str(n)
def words(s):
    s = s.lower().replace("’", "'").replace("%", " percent").replace("-", " ")
    s = re.sub(r"\d+", lambda m: num(int(m.group())), s)
    return re.sub(r"[^a-z0-9' ]", " ", s).split()
def dist(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[-1]
for log in sys.argv[1:]:
    texts, trans = [], []
    for line in open(log, errors="replace"):
        m = re.search(r"text=(['\"])(.*)\1\s*$", line)
        if line.startswith("[turn") and m: texts.append(m.group(2).encode().decode("unicode_escape", errors="replace") if "\\" in m.group(2) else m.group(2))
        m = re.match(r"\S+\.wav: (.*)", line)
        if m: trans.append(m.group(1))
    bad = E = N = 0
    for i, (t, a) in enumerate(zip(texts, trans)):
        wt, wa = words(t), words(a)
        if len(t) >= 300:   # a text cut at 300 characters by an older rt2.py: its last word is partial, compare with the transcript's start
            wt = wt[:-1]
            e = min(dist(wt, wa[:n]) for n in range(max(1, len(wt) - 3), len(wt) + 4))
        else:
            e = dist(wt, wa)
        E += e; N += len(wt)
        if e:
            bad += 1
            kind = "audio ends early" if len(t) < 300 and len(wa) < len(wt) - 3 and wt[:len(wa) - 1] == wa[:len(wa) - 1] else "words differ"
            print(f"  reply {i + 1}: {e} of {len(wt)} words, {kind}\n    text : {t[:160]}\n    heard: {a[:160]}")
    print(f"{log}: replies {len(texts)} (transcripts {len(trans)}), with differences {bad}, words {E}/{N}")
