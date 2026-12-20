import boto3
br = boto3.client("bedrock-runtime", region_name="eu-west-1")
try:
    br.converse(modelId="eu.amazon.nova-lite-v1:0",
                messages=[{"role": "user", "content": [{"text": "hi"}]}])
except Exception as e:
    print(e)