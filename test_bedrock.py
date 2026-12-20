import boto3

br = boto3.client("bedrock-runtime", region_name="us-east-1")

frame = "frames/f_0100.jpg"   # change to a cooking frame you picked
speech = "गाजर को घी में भून लो"   # change to a real sentence from the transcript

img = open(frame, "rb").read()

resp = br.converse(
    modelId="us.amazon.nova-lite-v1:0",
    messages=[{"role": "user", "content": [
        {"image": {"format": "jpeg", "source": {"bytes": img}}},
        {"text": f'The cook says: "{speech}"\n'
                 "Describe the cooking action in this frame: which ingredient, "
                 "how much, and what the food in the pan looks like (color, texture). "
                 "Be specific and short."}
    ]}],
)

print(resp["output"]["message"]["content"][0]["text"])