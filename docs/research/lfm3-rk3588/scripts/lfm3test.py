#!/usr/bin/env python3
"""LFM3 tests against a running llama-server. Usage: lfm3test.py <test> [port]"""
import base64, json, os, sys, time, urllib.request, wave

PORT = int(sys.argv[2]) if __name__ == "__main__" and len(sys.argv) > 2 else 8099
BASE = f"http://127.0.0.1:{PORT}"
HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "lfm3-tests")
os.makedirs(OUT, exist_ok=True)

IMAGES = {
    "pizza": f"{HOME}/vlm-bench/Qwen3-VL-4B-NPU/Pizza.jpg",
    "wall": f"{HOME}/vlm-bench/Qwen3-VL-4B-NPU/ChineseWall.jpg",
    "moon": f"{HOME}/vlm-bench/Qwen3-VL-4B-NPU/Moon.jpg",
    "cats": f"{HOME}/llama.cpp-upstream/tools/mtmd/test-1.jpeg",
}

TOOLS = [
    {"type": "function", "function": {"name": "set_light", "description": "Turn a light on or off, optionally with a brightness",
        "parameters": {"type": "object", "properties": {
            "room": {"type": "string", "description": "room name, e.g. kitchen"},
            "state": {"type": "string", "enum": ["on", "off"]},
            "brightness": {"type": "integer", "description": "0-100 percent"}}, "required": ["room", "state"]}}},
    {"type": "function", "function": {"name": "set_timer", "description": "Start a countdown timer",
        "parameters": {"type": "object", "properties": {
            "minutes": {"type": "number"}, "label": {"type": "string"}}, "required": ["minutes"]}}},
    {"type": "function", "function": {"name": "get_weather", "description": "Get the weather forecast for a city",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "day": {"type": "string", "enum": ["today", "tomorrow"]}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "play_music", "description": "Play music by artist, genre or playlist",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]

# (prompt, expected tool name or None for a plain answer, expected argument substrings)
COMMANDS = [
    ("Turn on the kitchen lights.", "set_light", ["kitchen", "on"]),
    ("Set a timer for ten minutes for the pasta.", "set_timer", ["10"]),
    ("What's the weather going to be like in Bucharest tomorrow?", "get_weather", ["Bucharest", "tomorrow"]),
    ("Dim the bedroom light to thirty percent.", "set_light", ["bedroom", "30"]),
    ("Play some jazz.", "play_music", ["jazz"]),
    ("Switch off the lights in the living room.", "set_light", ["living", "off"]),
    ("How many minutes are there in two hours?", None, ["120"]),
]

SYSTEM = "You are a home assistant running on a small device. Use the tools when the user asks for an action. Answer briefly."


def post(path, body, timeout=600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
        ctype = r.headers.get("Content-Type", "")
    dt = time.time() - t
    return (json.loads(data) if "json" in ctype else data), dt


def data_url(path, mime):
    with open(path, "rb") as f:
        return f"data:{mime};base64," + base64.b64encode(f.read()).decode()


def timings(r):
    t = r.get("timings", {})
    return (f"prompt {t.get('prompt_n','?')} tok {t.get('prompt_ms',0)/1000:.2f}s ({t.get('prompt_per_second',0):.1f} t/s), "
            f"gen {t.get('predicted_n','?')} tok ({t.get('predicted_per_second',0):.1f} t/s)")


def check_call(msg, want_tool, want_args):
    calls = msg.get("tool_calls") or []
    if want_tool is None:
        txt = msg.get("content") or ""
        ok = not calls and all(a.lower() in txt.lower() for a in want_args)
        return ok, f"text: {txt.strip()[:120]!r}" + (f" calls={calls}" if calls else "")
    if not calls:
        return False, f"NO CALL, text: {(msg.get('content') or '').strip()[:120]!r}"
    c = calls[0]["function"]
    args = c.get("arguments", "")
    ok = c["name"] == want_tool and all(a.lower() in str(args).lower() for a in want_args)
    return ok, f"{c['name']}({args})"


def run_tools(user_content_fn, label):
    n_ok = 0
    for i, (prompt, tool, args) in enumerate(COMMANDS):
        content = user_content_fn(i, prompt)
        r, dt = post("/v1/chat/completions", {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
                                              "tools": TOOLS, "temperature": 0.1, "top_k": 50, "max_tokens": 200})
        ok, desc = check_call(r["choices"][0]["message"], tool, args)
        n_ok += ok
        print(f"[{label}] {'PASS' if ok else 'FAIL'} {dt:5.2f}s | {prompt!r} -> {desc} | {timings(r)}", flush=True)
    print(f"[{label}] tool-call score: {n_ok}/{len(COMMANDS)}", flush=True)


def t_text_tools():
    run_tools(lambda i, p: p, "text-tools")


def t_vision():
    qs = {"pizza": "Describe this image in two sentences.",
          "wall": "Where was this photo probably taken? Answer in one sentence.",
          "moon": "What is shown here? One sentence.",
          "cats": "How many animals are in this picture and what are they doing?"}
    for k, q in qs.items():
        mime = "image/png" if IMAGES[k].endswith(".png") else "image/jpeg"
        r, dt = post("/v1/chat/completions", {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url(IMAGES[k], mime)}}, {"type": "text", "text": q}]}],
            "temperature": 0.1, "top_k": 50, "max_tokens": 120})
        txt = (r["choices"][0]["message"].get("content") or "").strip().replace("\n", " ")
        print(f"[vision] {k}: {dt:5.2f}s total | {timings(r)}\n         -> {txt[:300]}", flush=True)


def t_vision_tool():
    """Image + text instruction that should end in a tool call (agent use)."""
    r, dt = post("/v1/chat/completions", {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": data_url(IMAGES["pizza"], "image/jpeg")}},
        {"type": "text", "text": "This is dinner. Set a timer so I know when it's done baking, about 12 minutes."}]}],
        "tools": TOOLS, "temperature": 0.1, "max_tokens": 200})
    ok, desc = check_call(r["choices"][0]["message"], "set_timer", ["12"])
    print(f"[vision-tool] {'PASS' if ok else 'FAIL'} {dt:5.2f}s -> {desc} | {timings(r)}", flush=True)


def t_decision():
    qs = {
        "food": {"type": "noul", "instructions": "Is there food in the picture?"},
        "kind": {"type": "choice", "instructions": "What kind of scene is this?",
                 "criteria": {"food": "A meal or dish", "landscape": "Outdoor landscape or building", "space": "Space or sky", "animals": "Animals"}},
        "count": {"type": "choice", "instructions": "How many living animals are visible?",
                  "criteria": {"zero": "None", "one": "One", "two": "Two", "more": "Three or more"}},
        "appeal": {"type": "score", "instructions": "How appetizing is this image?", "criteria": ["Not at all", "Somewhat", "Very"]},
    }
    for k in IMAGES:
        mime = "image/jpeg"
        r, dt = post("/v1/systemone", {"state": None, "files": [data_url(IMAGES[k], mime)], "questions": qs})
        ans = r.get("answers", r)
        short = {q: (a.get("choice") or a.get("choices") or (round(a["noul"], 2) if "noul" in a else None) or round(a.get("score", 0), 2)) for q, a in ans.items()} if isinstance(ans, dict) else ans
        print(f"[decision] {k}: {dt:5.2f}s -> {short}", flush=True)
    # text-only routing, several requests
    tickets = ["Turn the heating up in the bedroom", "Is it going to rain in Cluj tomorrow?", "Play the radio", "Remind me to call mom at 5"]
    rq = {"intent": {"type": "choice", "instructions": "Which skill should handle this command?",
                     "criteria": {"climate": "heating, cooling", "weather": "forecast", "media": "music, radio", "reminder": "reminders, alarms"}}}
    for t in tickets:
        r, dt = post("/v1/systemone", {"state": t, "questions": rq})
        a = r.get("answers", {}).get("intent", {})
        print(f"[decision] {t!r}: {dt*1000:6.0f} ms -> {a.get('choice')} ({a.get('confidence', 0):.2f})", flush=True)


def t_tts():
    """Synthesize the voice commands with LFM3-Audio (inputs for the Omni tests), and time them."""
    for i, (prompt, _, _) in enumerate(COMMANDS):
        for voice in (["female", "male"] if i == 0 else ["female"]):
            body, dt = post("/tts", {"input": prompt, "voice": voice})
            path = f"{OUT}/cmd{i}-{voice}.wav"
            with open(path, "wb") as f:
                f.write(body)
            with wave.open(path) as w:
                secs = w.getnframes() / w.getframerate()
                rate = w.getframerate()
            print(f"[tts] cmd{i} {voice}: {secs:.2f}s audio @{rate}Hz in {dt:.2f}s (RTF {dt/secs:.2f}) -> {path}", flush=True)


def t_asr():
    for i, (prompt, _, _) in enumerate(COMMANDS):
        path = f"{OUT}/cmd{i}-female.wav"
        r, dt = post("/v1/chat/completions", {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "Transcribe the audio."},
            {"type": "input_audio", "input_audio": {"data": base64.b64encode(open(path, 'rb').read()).decode(), "format": "wav"}}]}],
            "temperature": 0, "max_tokens": 60})
        print(f"[asr] cmd{i}: {dt:5.2f}s -> {(r['choices'][0]['message'].get('content') or '').strip()!r} (said: {prompt!r})", flush=True)


def audio_part(i):
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(open(f"{OUT}/cmd{i}-female.wav", 'rb').read()).decode(), "format": "wav"}}


def t_voice_tools():
    run_tools(lambda i, p: [audio_part(i)], "voice-tools")


def t_voice_image():
    """Spoken question about an image (Omni)."""
    q =f"{OUT}/q-image.wav"
    if os.path.exists(q):
        r, dt = post("/v1/chat/completions", {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url(IMAGES['pizza'], 'image/jpeg')}},
            {"type": "input_audio", "input_audio": {"data": base64.b64encode(open(q, 'rb').read()).decode(), "format": "wav"}}]}],
            "temperature": 0.1, "max_tokens": 120})
        print(f"[voice+image] {dt:5.2f}s | {timings(r)}\n         -> {(r['choices'][0]['message'].get('content') or '').strip()[:300]}", flush=True)


def t_tts_extra():
    for name, text in [("q-image", "What food is this, and does it look ready to eat?")]:
        body, dt = post("/tts", {"input": text, "voice": "female"})
        open(f"{OUT}/{name}.wav", "wb").write(body)
        print(f"[tts] {name} in {dt:.2f}s", flush=True)


if __name__ == "__main__":
    globals()["t_" + sys.argv[1].replace("-", "_")]()
