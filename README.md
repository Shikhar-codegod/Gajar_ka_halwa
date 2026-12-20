# Andaaz Se

**Haathon ka jaadu, turned into a recipe a beginner can follow.**

Built for WinterHacks 2026 (AWS). Problem statement: *Andaaz Se*.

- Demo video: https://www.youtube.com/watch?v=eTADH7N4q-Q
- Live recipe page (hosted on Amazon S3): http://andaaz-final-shikhar-2026.s3-website-us-east-1.amazonaws.com

## The problem

Home cooks like dadi cook by feel. Ask how much ghee and she says "thoda sa". Ask how long and she says "jab tak khushboo aaye". The words are on the audio, but the real amount is in her hands and the look of the pan, so a transcript alone can't become a recipe.

## What it does

Andaaz Se takes a phone video of someone cooking and produces a recipe page with:

- numbered steps, each with the cook's **original Hindi words**
- **cue photos**: the video frame that shows what the food should look like at that step
- a **confidence flag on every amount**. Vague amounts ("thoda", "ek katori", "ek chammach") are marked "please confirm" instead of guessed, and the user types the real amount on the page
- a list of **what the video did not say** and **words the transcript may have misheard**

## How it works

![Architecture](architecture_slide.png)

1. The video is uploaded to **Amazon S3**.
2. **Amazon Transcribe** turns Hindi and English speech into text with a timestamp on every word.
3. `segments.py` groups words into sentences and pairs each sentence with the video frame from the same moment (frames are cut with ffmpeg, one every 2 seconds).
4. **Amazon Rekognition** labels each frame and drops talking-head close-ups, so only the pan and hands go on.
5. `make_recipe.py` sends the timeline and frames to one model call that writes the recipe JSON with cues, quantities, confidence and evidence gaps.
6. A rule in the code, `enforce_flags`, forces every vague word (thoda, zara, katori, chammach and similar) to `needs_confirmation = true`, even if the model sounds confident.
7. `index.html` renders `recipe.json` as the recipe page, hosted as a static website on **Amazon S3**.

## AWS services used

| Service | What it does here |
|---|---|
| Amazon S3 | stores the video and transcript; hosts the recipe page |
| Amazon Transcribe | Hindi and English speech to text, with word timestamps |
| Amazon Rekognition | filters frames (removes face close-ups) |

## An honest note about Amazon Bedrock

The recipe-writing step was designed for Amazon Bedrock (Nova). On my new AWS account every Bedrock call returned `ValidationException: Operation not allowed`, in the console and through the API, in every region I tried. AWS Support's automated reply said access could not be approved for now. So the recipe step uses the Gemini API instead.

The model call is isolated in one function, `call_model()` in `make_recipe.py`. `call_bedrock()` is already written. Setting `USE_BEDROCK=1` switches to it with no other change.

## Run it yourself

Requirements: Python 3.10+, ffmpeg, an AWS account with S3 and Transcribe access, and a Gemini API key.

```
pip install boto3
aws configure
```

```
# 1. upload and transcribe
aws s3 cp video.mp4 s3://YOUR-BUCKET/video.mp4
aws transcribe start-transcription-job --transcription-job-name JOB1 --media MediaFileUri=s3://YOUR-BUCKET/video.mp4 --identify-multiple-languages --language-options hi-IN en-IN --output-bucket-name YOUR-BUCKET --region us-east-1
aws s3 cp s3://YOUR-BUCKET/JOB1.json .

# 2. frames and timed segments (edit the file name at the top of segments.py to JOB1.json)
mkdir frames
ffmpeg -i video.mp4 -vf "fps=1/2" -q:v 3 frames/f_%04d.jpg
python segments.py

# 3. recipe (needs rekognition:DetectLabels permission)
export GEMINI_API_KEY=...        # PowerShell: $env:GEMINI_API_KEY = "..."
python make_recipe.py --start 0 --end 120

# 4. view the page
python -m http.server 8000       # open http://localhost:8000
```

## What is not built yet

- **Calibration clip.** The cook pours her "thoda sa" into a measuring spoon on camera, and those amounts become ground truth. `make_recipe.py` already reads an optional `calibration.json`, but I have not recorded the clip.
- **Amazon Polly read-aloud** for hands-free cooking.
- **Bedrock** as the recipe model, once account access is enabled.

## Known limits

- Transcribe makes mistakes on noisy kitchen audio. The page lists words it flagged as doubtful, and a human should review the recipe before cooking.
- Amounts that appear only as on-screen text can be read by the model, but a cook's hand gestures are not measured. That is why those amounts are flagged.
- The output varies a little between runs, so review `recipe.json` before publishing it.

## Files

- `segments.py`: transcript to timed sentences paired with frames
- `make_recipe.py`: frame filtering, recipe model call, vague-amount guard
- `index.html`: the recipe page
- `architecture_slide.png`: architecture diagram
