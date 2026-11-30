#!/usr/bin/env python3
"""Realtime voice-agent test: stream a spoken command at real-time pace over /v1/realtime,
then measure time to first text / first audio / tool call after the end of speech.
Usage: rt.py <port> <wav> <mode: tools|speak> [out.wav]"""
import asyncio, base64, json, sys, time, wave
import numpy as np, websockets

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lfm3test import TOOLS, SYSTEM

PORT, WAV, MODE = int(sys.argv[1]), sys.argv[2], sys.argv[3]
OUTWAV = sys.argv[4] if len(sys.argv) > 4 else None


def tools_rt():
    return [{"type": "function", "name": t["function"]["name"], "description": t["function"]["description"],
             "parameters": t["function"]["parameters"]} for t in TOOLS]


async def main():
    with wave.open(WAV) as w:
        rate, pcm = w.getframerate(), w.readframes(w.getnframes())
    secs = len(pcm) / 2 / rate
    async with websockets.connect(f"ws://127.0.0.1:{PORT}/v1/realtime", max_size=None) as ws:
        created = json.loads(await ws.recv())
        out_rate = created.get("session", {}).get("audio", {}).get("output", {}).get("format", {}).get("rate", 24000)
        sess = {"type": "realtime", "instructions": SYSTEM, "audio": {"input": {"format": {"rate": rate}}},
                "output_modalities": ["text"] if MODE == "tools" else ["text", "audio"]}
        if MODE == "tools":
            sess["tools"] = tools_rt()
        await ws.send(json.dumps({"type": "session.update", "session": sess}))
        chunk = int(rate * 0.08) * 2
        t_start = time.time()
        for i in range(0, len(pcm), chunk):  # real-time pace, like a microphone
            await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm[i:i + chunk]).decode()}))
            await asyncio.sleep(0.08)
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        await ws.send(json.dumps({"type": "response.create"}))
        t_end = time.time()
        first_text = first_audio = None
        text, audio, calls = "", bytearray(), []
        while True:
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=300))
            ty = ev.get("type", "")
            now = time.time() - t_end
            if ty == "response.output_text.delta" or ty == "response.output_audio_transcript.delta":
                first_text = first_text or now
                text += ev.get("delta", "")
            elif ty == "response.output_audio.delta":
                first_audio = first_audio or now
                audio += base64.b64decode(ev["delta"])
            elif ty == "response.function_call_arguments.done":
                first_text = first_text or now
                calls.append(f"{ev.get('name')}({ev.get('arguments')})")
            elif ty == "response.output_item.done" and ev.get("item", {}).get("type") == "function_call":
                it = ev["item"]
                s = f"{it.get('name')}({it.get('arguments')})"
                if s not in calls:
                    calls.append(s)
            elif ty == "error":
                print("ERROR", ev)
                break
            elif ty == "response.done":
                break
        total = time.time() - t_end
        a_secs = len(audio) / 2 / out_rate
        if OUTWAV and audio:
            with wave.open(OUTWAV, "wb") as o:
                o.setnchannels(1); o.setsampwidth(2); o.setframerate(out_rate); o.writeframes(bytes(audio))
        ft = f"{first_text:.2f}s" if first_text else "-"
        fa = f"{first_audio:.2f}s" if first_audio else "-"
        print(f"[realtime-{MODE}] speech {secs:.2f}s (streamed in {t_end - t_start:.2f}s) | after end of speech: first text/call {ft}, "
              f"first audio {fa}, done {total:.2f}s | audio out {a_secs:.2f}s"
              + (f" (gen RTF {(total - (first_audio or 0)) / a_secs:.2f})" if a_secs else "")
              + f" | calls={calls} text={text.strip()[:200]!r}", flush=True)


asyncio.run(main())
