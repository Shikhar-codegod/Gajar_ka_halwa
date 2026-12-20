"""
Andaaz Se - turn a timed transcript + video frames into a beginner recipe.

Pipeline:
  segments.json (from Transcribe) + frames/ (from ffmpeg)
    -> drop short/noisy segments, split long ones
    -> Amazon Rekognition drops talking-head close-ups
    -> ONE swappable model call (Gemini now, Bedrock later) writes the recipe JSON
    -> recipe.json

Run (PowerShell, from D:\winterhaxx):
    $env:GEMINI_API_KEY = "your-key"
    python make_recipe.py --start 182 --end 480

Swap to Bedrock when it unlocks:
    $env:USE_BEDROCK = "1"
"""
import argparse
import base64
import json
import os
import re
import sys
import urllib.error
import urllib.request

import boto3

sys.stdout.reconfigure(encoding="utf-8")

SEGMENTS_FILE = "segments.json"
FRAMES_DIR = "frames"
CACHE_FILE = "rekognition_cache.json"
CALIBRATION_FILE = "calibration.json"   # optional: {"ghee": "thoda sa = 2 tbsp", ...}
OUT_FILE = "recipe.json"

SECONDS_PER_FRAME = 2      # must match ffmpeg fps=1/2
MAX_SEG_SECONDS = 12       # split segments longer than this
MIN_SEG_SECONDS = 2        # drop segments shorter than this (crew chatter)
MAX_FRAMES = 24            # cap images sent to the model
FACE_AREA_LIMIT = 0.10     # a face bigger than 10% of the frame = talking-head close-up

PROMPT = """You are converting a cook's running commentary (Hindi/Hinglish) into a recipe a first-time cook can follow.
Input: a timestamped timeline of speech, with video frames labelled by filename and time.

Rules:
1. Output ONLY JSON with this shape:
{
  "ingredients": [{"name", "original_quote", "quantity": {"estimate", "unit", "range"}, "confidence", "basis", "needs_confirmation"}],
  "steps": [{"n", "action", "time_range", "original_quote",
             "cues": [{"type": "color|smell|sound|texture|time", "text", "original_quote", "cue_frame"}],
             "quantities": [{"item", "estimate", "unit", "range", "confidence", "basis", "needs_confirmation"}],
             "evidence": "speech|visual|both"}],
  "evidence_gaps": [],
  "excluded_as_not_recipe": []
  "transcript_doubts": []
}
2. A cue is anything sensory (colour, smell, sound, texture, time-until-X). NEVER drop a cue. Keep the original Hindi quote.
3. For vague amounts ("thoda sa", "bas itna") give an estimate, a range, confidence 0-1, and the basis
   (e.g. "steel katori visible"). If confidence < 0.6 set needs_confirmation=true.
4. Numbers in stories or memories are NOT recipe quantities.
5. Never invent an ingredient, step or cue that the speech or frames do not support. Put uncertainty in evidence_gaps.
6. cue_frame must be one of the frame filenames provided.
7. Speech and the frame at the same timestamp may show different things. Mark evidence honestly.
8. original_quote must be copied from a segment whose time falls inside that step's time_range. If no spoken line supports the step, leave original_quote empty, set evidence to "visual", and use confidence 0.5 or lower with needs_confirmation=true.
9. Never describe actions (like "stir continuously") that neither the speech nor a frame clearly shows.
10. The transcript has speech-recognition errors. When a word looks wrong or ambiguous (for example "पान" might be "पानी" or "pan"), do not guess silently. Add it to a "transcript_doubts" list with the original word and your possible readings.
11. If an amount comes from on-screen text rather than the cook's words, say so in basis ("overlay"). Instructions like "don't add sugar yet" are cues; put them in cues[] with type "rule".
12. Vague words (थोड़ा, थोड़ी, थोड़ा सा, ज़रा, नाम भर) mean the amount is unknown. Never convert them into a unit such as "pinch" or "tsp" unless a measuring tool or on-screen text shows the amount. Otherwise leave estimate null and set needs_confirmation=true.
13. One action per step. If a word is listed in transcript_doubts, write the action so it covers both readings (for example "warm liquid or pan") instead of picking one. Cue types must be color, smell, sound, texture, time or rule. An action is not a cue.
14. Always read any on-screen text (overlays) in the frames and use it for amounts, with basis "overlay".
"""


# ---------- model calls (the ONLY part that changes between providers) ----------

def call_gemini(parts):
    key = os.environ["GEMINI_API_KEY"]
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    gparts = []
    for p in parts:
        if p["type"] == "text":
            gparts.append({"text": p["text"]})
        else:
            data = base64.b64encode(open(p["path"], "rb").read()).decode()
            gparts.append({"inline_data": {"mime_type": "image/jpeg", "data": data}})
    body = {
        "contents": [{"role": "user", "parts": gparts}],
        "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    try:
        with urllib.request.urlopen(req, timeout=240) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"Gemini error {e.code}: {e.read().decode()[:400]}\n"
                 "If the model name is rejected, set GEMINI_MODEL to a current one from aistudio.google.com.")
    return data["candidates"][0]["content"]["parts"][0]["text"]


def call_bedrock(parts):
    br = boto3.client("bedrock-runtime", region_name="us-east-1")
    content = []
    for p in parts:
        if p["type"] == "text":
            content.append({"text": p["text"]})
        else:
            content.append({"image": {"format": "jpeg", "source": {"bytes": open(p["path"], "rb").read()}}})
    r = br.converse(
        modelId=os.environ.get("BEDROCK_MODEL", "us.amazon.nova-lite-v1:0"),
        messages=[{"role": "user", "content": content}],
        inferenceConfig={"temperature": 0.2, "maxTokens": 4000},
    )
    return r["output"]["message"]["content"][0]["text"]


def call_model(parts):
    return call_bedrock(parts) if os.environ.get("USE_BEDROCK") == "1" else call_gemini(parts)


# ---------- timeline preparation ----------

def split_long(seg):
    dur = seg["end"] - seg["start"]
    if dur <= MAX_SEG_SECONDS:
        return [seg]
    sentences = [s for s in re.split(r"(?<=[।?!.])\s+", seg["text"]) if s.strip()]
    total = sum(len(s) for s in sentences) or 1
    out, t = [], seg["start"]
    for s in sentences:
        d = dur * len(s) / total
        out.append({"start": t, "end": t + d, "text": s})
        t += d
    return out


def frame_name(t):
    return f"f_{int(t // SECONDS_PER_FRAME) + 1:04d}.jpg"


def frames_for(seg):
    names = []
    for t in (seg["start"], (seg["start"] + seg["end"]) / 2, seg["end"]):
        n = frame_name(t)
        if n not in names and os.path.exists(os.path.join(FRAMES_DIR, n)):
            names.append(n)
    return names


def load_cache():
    if os.path.exists(CACHE_FILE):
        return json.load(open(CACHE_FILE, encoding="utf-8"))
    return {}


def frame_is_useful(name, rek, cache):
    """Amazon Rekognition: reject talking-head close-ups (big face in frame)."""
    if name not in cache:
        img = open(os.path.join(FRAMES_DIR, name), "rb").read()
        resp = rek.detect_labels(Image={"Bytes": img}, MaxLabels=25, MinConfidence=60)
        labels, face_area = [], 0.0
        for lab in resp["Labels"]:
            labels.append(lab["Name"])
            if lab["Name"] == "Face":
                for inst in lab.get("Instances", []):
                    bb = inst["BoundingBox"]
                    face_area = max(face_area, bb["Width"] * bb["Height"])
        cache[name] = {"labels": labels, "face_area": round(face_area, 3),
                       "keep": face_area < FACE_AREA_LIMIT}
    return cache[name]["keep"]

import unicodedata

VAGUE = ["थोड़ा", "थोड़ी", "थोड़े", "ज़रा", "जरा", "नाम भर", "अंदाज" , "कटोरी", "चम्मच"]

def _vague(quote):
    q = unicodedata.normalize("NFD", quote or "")
    return any(unicodedata.normalize("NFD", w) in q for w in VAGUE)

def enforce_flags(recipe):
    def fix(item, quote):
        basis = str(item.get("basis", "")).lower()
        if _vague(quote) and "overlay" not in basis and "calibration" not in basis:
            item["needs_confirmation"] = True
            item["confidence"] = min(float(item.get("confidence") or 0), 0.5)
    for ing in recipe.get("ingredients", []):
        fix(ing, ing.get("original_quote"))
    for st in recipe.get("steps", []):
        for q in st.get("quantities", []):
            fix(q, st.get("original_quote"))
    return recipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, default=182, help="first second of the cooking part")
    ap.add_argument("--end", type=float, default=600, help="last second to use")
    args = ap.parse_args()

    segments = json.load(open(SEGMENTS_FILE, encoding="utf-8"))
    segments = [s for s in segments
                if s["start"] >= args.start and s["end"] <= args.end
                and (s["end"] - s["start"]) >= MIN_SEG_SECONDS]
    timeline = [piece for s in segments for piece in split_long(s)]
    if not timeline:
        sys.exit("No segments in that time range. Check --start/--end and segments.json.")
    print(f"{len(timeline)} speech segments in {args.start:.0f}-{args.end:.0f}s")

    # Rekognition filter
    rek = boto3.client("rekognition", region_name="us-east-1")
    cache = load_cache()
    kept, dropped = set(), set()
    for seg in timeline:
        seg["frames"] = []
        for n in frames_for(seg):
            if frame_is_useful(n, rek, cache):
                seg["frames"].append(n)
                kept.add(n)
            else:
                dropped.add(n)
    json.dump(cache, open(CACHE_FILE, "w", encoding="utf-8"), indent=1)
    print(f"Rekognition: kept {len(kept)} frames, dropped {len(dropped)} face close-ups")

    # cap total images
    ordered = sorted(kept)
    if len(ordered) > MAX_FRAMES:
        step = len(ordered) / MAX_FRAMES
        ordered = [ordered[int(i * step)] for i in range(MAX_FRAMES)]
    allowed = set(ordered)

    # build prompt parts
    prompt = PROMPT
    if os.path.exists(CALIBRATION_FILE):
        prompt += "\nCALIBRATION (ground truth, measured by the cook; use confidence ~0.9 for these):\n"
        prompt += open(CALIBRATION_FILE, encoding="utf-8").read() + "\n"
    parts = [{"type": "text", "text": prompt + "\nTIMELINE:\n"}]
    sent = set()
    for seg in timeline:
        parts.append({"type": "text",
                      "text": f'\n[{seg["start"]:.0f}s-{seg["end"]:.0f}s] "{seg["text"]}"'})
        for n in seg["frames"]:
            if n in allowed and n not in sent:
                t = (int(n[2:6]) - 1) * SECONDS_PER_FRAME
                parts.append({"type": "text", "text": f"FRAME {n} (t={t}s):"})
                parts.append({"type": "image", "path": os.path.join(FRAMES_DIR, n)})
                sent.add(n)

    provider = "Bedrock" if os.environ.get("USE_BEDROCK") == "1" else "Gemini"
    print(f"Sending {len(timeline)} segments and {len(sent)} frames to {provider}...")
    raw = call_model(parts)

    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        recipe = json.loads(text)
    except json.JSONDecodeError:
        open("recipe_raw.txt", "w", encoding="utf-8").write(raw)
        sys.exit("Model did not return valid JSON. Raw output saved to recipe_raw.txt - send me that file.")
        
    recipe = enforce_flags(recipe)
    json.dump(recipe, open(OUT_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nSaved {OUT_FILE}")
    print(f"Ingredients: {len(recipe.get('ingredients', []))}   Steps: {len(recipe.get('steps', []))}")

    flagged = [i["name"] for i in recipe.get("ingredients", []) if i.get("needs_confirmation")]
    for st in recipe.get("steps", []):
        flagged += [q.get("item", "?") for q in st.get("quantities", []) if q.get("needs_confirmation")]
    print("Needs confirmation:", ", ".join(flagged) if flagged else "none")
    for gap in recipe.get("evidence_gaps", []):
        print(" - gap:", gap)


if __name__ == "__main__":
    main()