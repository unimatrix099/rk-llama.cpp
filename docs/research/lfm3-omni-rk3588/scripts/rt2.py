#!/usr/bin/env python3
"""Realtime voice test of /v1/realtime with a playback check.

Each wav is one user turn in the same session: it is streamed at real-time pace like a microphone, then the reply
(text + audio) is collected. For every audio chunk the arrival time is compared with the moment a player that
started at the first chunk would need it: a positive lag means the player would run dry (a gap in the speech).

Usage: rt2.py <port> <out-prefix> <wav> [<wav> ...]      env: SYSTEM (instructions), TOOLS=1 (offer the tools)
Prints one line per turn; writes <out-prefix>-t<n>.wav.
"""
import asyncio, base64, json, os, sys, time, wave
import websockets

PORT, PREFIX, WAVS = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
SYSTEM = os.environ.get("SYSTEM", "You are a helpful assistant running on a small device. Answer briefly.")


def tools_rt():
    sys.path.insert(0, os.path.expanduser("~/lfm3-tests"))
    from lfm3test import TOOLS
    return [{"type": "function", "name": t["function"]["name"], "description": t["function"]["description"],
             "parameters": t["function"]["parameters"]} for t in TOOLS]


async def turn(ws, n, path, out_rate):
    with wave.open(path) as w:
        rate, pcm = w.getframerate(), w.readframes(w.getnframes())
    secs = len(pcm) / 2 / rate
    chunk = int(rate * 0.08) * 2
    for i in range(0, len(pcm), chunk):
        await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm[i:i + chunk]).decode()}))
        await asyncio.sleep(0.08)
    await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
    await ws.send(json.dumps({"type": "response.create"}))
    t_end = time.time()
    first_text = first_audio = None
    text, audio, calls = "", bytearray(), []
    worst_lag, n_late = -1e9, 0
    while True:
        ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=300))
        ty, now = ev.get("type", ""), time.time() - t_end
        if ty in ("response.output_text.delta", "response.output_audio_transcript.delta"):
            first_text = first_text or now
            text += ev.get("delta", "")
        elif ty == "response.output_audio.delta":
            first_audio = first_audio or now
            # the player needs this chunk when everything before it has been played
            lag = now - (first_audio + len(audio) / 2 / out_rate)
            worst_lag = max(worst_lag, lag)
            n_late += lag > 0.0005
            audio += base64.b64decode(ev["delta"])
        elif ty == "response.output_item.done" and ev.get("item", {}).get("type") == "function_call":
            it = ev["item"]
            calls.append(f"{it.get('name')}({it.get('arguments')})")
        elif ty == "error":
            print("ERROR", ev, flush=True)
            break
        elif ty == "response.done":
            break
    total = time.time() - t_end
    a_secs = len(audio) / 2 / out_rate
    if audio:
        with wave.open(f"{PREFIX}-t{n}.wav", "wb") as o:
            o.setnchannels(1); o.setsampwidth(2); o.setframerate(out_rate); o.writeframes(bytes(audio))
    ft = f"{first_text:.2f}s" if first_text else "-"
    fa = f"{first_audio:.2f}s" if first_audio else "-"
    speed = f"{a_secs / (total - first_audio):.2f}x real time, worst lag {worst_lag * 1000:+.0f} ms, late chunks {n_late}" if a_secs else "no audio"
    print(f"[turn {n}] heard {secs:.2f}s | first text {ft}, first audio {fa}, done {total:.2f}s | audio {a_secs:.2f}s, {speed}"
          f" | calls={calls} text={text.strip()[:300]!r}", flush=True)


async def main():
    async with websockets.connect(f"ws://127.0.0.1:{PORT}/v1/realtime", max_size=None) as ws:
        created = json.loads(await ws.recv())
        out_rate = created.get("session", {}).get("audio", {}).get("output", {}).get("format", {}).get("rate", 24000)
        with wave.open(WAVS[0]) as w:
            rate = w.getframerate()
        sess = {"type": "realtime", "instructions": SYSTEM, "audio": {"input": {"format": {"rate": rate}}},
                "output_modalities": ["text", "audio"]}
        if os.environ.get("TOOLS"):
            sess["tools"] = tools_rt()
        await ws.send(json.dumps({"type": "session.update", "session": sess}))
        for n, path in enumerate(WAVS, 1):
            await turn(ws, n, path, out_rate)


asyncio.run(main())
