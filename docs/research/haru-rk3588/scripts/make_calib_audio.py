#!/usr/bin/env python3
"""Builds the calibration sessions for Haru's GPTQ: user audio made of FLEURS validation sentences (read speech,
the nine languages Haru speaks) with silences between them, in which the model answers.

Each session is <out>/<lang>-<i>.wav (16 kHz mono 16-bit): 1 s of silence, then UTTERANCES sentences each followed
by GAP seconds of silence. sessions.tsv lists file, Haru language code and the sentences.

usage: make_calib_audio.py <out dir>
"""
import array, json, os, struct, sys, urllib.error, urllib.parse, urllib.request, wave

# FLEURS config -> (Haru language, sessions)
LANGS = [("en_us", "en", 8), ("es_419", "es", 2), ("pt_br", "pt", 2), ("de_de", "de", 2), ("fr_fr", "fr", 2),
         ("cmn_hans_cn", "zh", 2), ("ja_jp", "ja", 2), ("ru_ru", "ru", 2), ("ko_kr", "ko", 2)]
UTTERANCES, GAP, RATE = 2, 6.0, 16000


def rows(config, offset, length):
    # the server refuses some splits ("scan size limit exceeded", es_419 validation): the next split stands in
    for split in ("validation", "test", "train"):
        q = urllib.parse.urlencode({"dataset": "google/fleurs", "config": config, "split": split, "offset": offset, "length": length})
        try:
            with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + q, timeout=60) as r:
                return json.load(r)["rows"]
        except urllib.error.HTTPError as e:
            print(config, split, "refused:", e.code, flush=True)
    raise RuntimeError("no split of %s could be read" % config)


def pcm(url):
    """The clip as 16-bit PCM bytes; the server sends 32-bit float or 16-bit PCM WAVE, mono, at RATE."""
    with urllib.request.urlopen(url, timeout=120) as r:
        b = r.read()
    assert b[:4] == b"RIFF" and b[8:12] == b"WAVE"
    at, fmt, data = 12, None, None
    while at + 8 <= len(b):
        tag, size = b[at:at + 4], struct.unpack("<I", b[at + 4:at + 8])[0]
        if tag == b"fmt ":
            fmt = struct.unpack("<HHIIHH", b[at + 8:at + 24])
        elif tag == b"data":
            data = b[at + 8:at + 8 + size]
        at += 8 + size + (size & 1)
    kind, channels, rate, _, _, bits = fmt
    assert channels == 1 and rate == RATE, fmt
    if kind == 1 and bits == 16:
        return data
    assert kind == 3 and bits == 32, fmt
    f = array.array("f"); f.frombytes(data[:len(data) // 4 * 4])
    return array.array("h", [max(-32768, min(32767, int(round(x * 32767.0)))) for x in f]).tobytes()


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    listing = open(os.path.join(out, "sessions.tsv"), "w")
    for config, lang, sessions in LANGS:
        # sentences 20.. of the split: the first ones are kept apart for evaluation
        try:
            got = rows(config, 20, sessions * UTTERANCES)
        except RuntimeError as e:
            # es_419 on 2026-12-21: every split is over the server's scan limit; the language is left out
            print("skipped:", e, flush=True)
            continue
        for s in range(sessions):
            name = "%s-%d.wav" % (lang, s)
            data, texts = b"\0" * (2 * RATE), []
            for u in range(UTTERANCES):
                row = got[s * UTTERANCES + u]["row"]
                data += pcm(row["audio"][0]["src"]) + b"\0" * (2 * int(GAP * RATE))
                texts.append(row.get("transcription", ""))
            w = wave.open(os.path.join(out, name), "wb")
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(data); w.close()
            listing.write("%s\t%s\t%.1f\t%s\n" % (name, lang, len(data) / 2 / RATE, " | ".join(texts)))
            print(name, "%.1f s" % (len(data) / 2 / RATE), flush=True)
    listing.close()


if __name__ == "__main__":
    main()
