import json

with open("halwa-final-1.json", encoding="utf-8") as f:
    data = json.load(f)
    
items = data["results"]["items"]
segments, words, start, last_end = [], [], None, None

for it in items:
    word = it["alternatives"][0]["content"]
    if it["type"] == "punctuation":
        if words:
            words[-1] += word
        continue
    s, e = float(it["start_time"]), float(it["end_time"])
    # start a new segment if there is a pause longer than 0.7s
    if words and s - last_end > 0.7:
        segments.append({"start": start, "end": last_end, "text": " ".join(words)})
        words, start = [], None
    if start is None:
        start = s
    words.append(word)
    last_end = e

if words:
    segments.append({"start": start, "end": last_end, "text": " ".join(words)})

for seg in segments:
    mid = (seg["start"] + seg["end"]) / 2
    seg["frame"] = f"frames/f_{int(mid // 2) + 1:04d}.jpg"

with open("segments.json", "w", encoding="utf-8") as f:
    json.dump(segments, f, ensure_ascii=False, indent=2)

print(len(segments), "segments saved")
for seg in segments[:5]:
    print(round(seg["start"]), seg["text"], "->", seg["frame"])