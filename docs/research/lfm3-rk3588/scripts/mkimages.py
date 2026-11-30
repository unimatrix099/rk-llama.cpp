#!/usr/bin/env python3
"""Builds the image accuracy set: synthetic images with exact answers plus the real photos on the board.
Writes <out>/set.json: [{file, question, answers (any of, lowercase substrings), kind}]"""
import json, os, random, sys
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
random.seed(42)
F = "/usr/share/fonts/truetype/dejavu/"
font = lambda size, bold=False: ImageFont.truetype(F + ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)
items = []


def add(img, name, q, answers, kind):
    p = f"{OUT}/{name}.png"
    img.save(p)
    items.append({"file": p, "question": q, "answers": [a.lower() for a in answers], "kind": kind})


# OCR: short codes
for i in range(6):
    code = "".join(random.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(3)) + "-" + str(random.randrange(100, 999))
    im = Image.new("RGB", (640, 360), random.choice(["white", "#f3efe0", "#e8f0ff"]))
    d = ImageDraw.Draw(im)
    d.text((60 + random.randrange(0, 120), 120 + random.randrange(-40, 60)), code, fill="black", font=font(72, True))
    add(im, f"ocr{i}", "What code is written in the image? Answer with the code only.", [code], "ocr")

# OCR: a price sign
for i, (item, price) in enumerate([("Coffee", "3.40"), ("Bread", "2.75"), ("Cheese", "11.90")]):
    im = Image.new("RGB", (640, 400), "#fff8dc")
    d = ImageDraw.Draw(im)
    d.rectangle([40, 40, 600, 360], outline="#8b0000", width=8)
    d.text((80, 90), item, fill="#222", font=font(64, True))
    d.text((80, 210), f"{price} EUR", fill="#8b0000", font=font(72, True))
    add(im, f"price{i}", f"How much does the {item.lower()} cost according to the sign? Answer with the number only.", [price, price.replace('.', ',')], "ocr")

# Counting
for i, n in enumerate([2, 3, 4, 5, 6, 7]):
    im = Image.new("RGB", (640, 480), "white")
    d = ImageDraw.Draw(im)
    boxes = []
    while len(boxes) < n:
        x, y, r = random.randrange(60, 580), random.randrange(60, 420), random.randrange(28, 45)
        if all((x - bx) ** 2 + (y - by) ** 2 > (r + br + 15) ** 2 for bx, by, br in boxes):
            boxes.append((x, y, r))
    color = random.choice(["red", "blue", "green", "orange", "purple"])
    for x, y, r in boxes:
        d.ellipse([x - r, y - r, x + r, y + r], fill=color, outline="black", width=2)
    words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}
    add(im, f"count{i}", "How many circles are in the image? Answer with a number only.", [str(n), words[n]], "count")

# Colors
for i, (name, rgb) in enumerate([("red", "#d62728"), ("green", "#2ca02c"), ("blue", "#1f4fd6"), ("yellow", "#f5d50a")]):
    im = Image.new("RGB", (480, 480), "white")
    d = ImageDraw.Draw(im)
    shape = random.choice(["square", "triangle"])
    if shape == "square":
        d.rectangle([120, 120, 360, 360], fill=rgb)
    else:
        d.polygon([(240, 90), (400, 380), (80, 380)], fill=rgb)
    add(im, f"color{i}", f"What color is the {shape}? Answer with one word.", [name], "color")

# Bar charts
for i in range(4):
    labels = ["A", "B", "C", "D"]
    vals = random.sample(range(10, 95), 4)
    im = Image.new("RGB", (640, 480), "white")
    d = ImageDraw.Draw(im)
    d.line([60, 420, 600, 420], fill="black", width=3)
    d.line([60, 40, 60, 420], fill="black", width=3)
    for j, (lab, v) in enumerate(zip(labels, vals)):
        x = 100 + j * 125
        d.rectangle([x, 420 - v * 4, x + 80, 420], fill="#4c72b0")
        d.text((x + 28, 430), lab, fill="black", font=font(32, True))
        d.text((x + 18, 420 - v * 4 - 40), str(v), fill="black", font=font(28))
    top = labels[vals.index(max(vals))]
    if i % 2 == 0:
        add(im, f"chart{i}", "Which bar is the tallest? Answer with its letter only.", [top], "chart")
    else:
        k = random.randrange(4)
        add(im, f"chart{i}", f"What is the value of bar {labels[k]}? Answer with the number only.", [str(vals[k])], "chart")

# Real photos (keywords any-of)
H = os.path.expanduser("~")
P = f"{H}/vlm-bench/Qwen3-VL-4B-NPU"
for f, q, a in [
    (f"{P}/Pizza.jpg", "What food is shown? Answer in a few words.", ["pizza"]),
    (f"{P}/ChineseWall.jpg", "Which famous landmark is this? Answer in a few words.", ["great wall"]),
    (f"{P}/Moon.jpg", "Who or what is the main subject, and where is it? Answer in one sentence.", ["astronaut"]),
    (f"{P}/Titanic.jpg", "What is shown in this image? Answer in one sentence.", ["ship", "titanic", "boat", "liner"]),
    (f"{P}/Singapore.jpg", "Which city is this? Answer with the city name.", ["singapore"]),
    (f"{H}/llama.cpp-upstream/tools/mtmd/test-1.jpeg", "What historic event is this newspaper front page about? Answer in a few words.", ["moon"]),
]:
    items.append({"file": f, "question": q, "answers": a, "kind": "photo"})

json.dump(items, open(f"{OUT}/set.json", "w"), indent=1)
print(f"{len(items)} items:", {k: sum(1 for i in items if i['kind'] == k) for k in sorted({i['kind'] for i in items})})
