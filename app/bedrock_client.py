from __future__ import annotations

import os
from typing import Optional, List

import boto3


class BedrockTextGenerator:
    """
    Minimal Bedrock runtime client for Amazon Nova.
    Uses environment AWS creds (including STS session token).
    """

    def __init__(self, model_id: Optional[str] = None, region: Optional[str] = None):
        self.model_id = model_id or os.getenv("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")
        self.region = region or os.getenv("AWS_REGION", "us-east-1")
        self.client = boto3.client("bedrock-runtime", region_name=self.region)

    def generate(self, prompt: str, max_tokens: int = 220, temperature: float = 0.2) -> str:
        print(">>> Calling Amazon Bedrock (Nova) <<<")
        resp = self.client.converse(
            modelId=self.model_id,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
        )
        blocks = resp["output"]["message"]["content"]
        parts: List[str] = [b["text"] for b in blocks if "text" in b]
        return "\n".join(parts).strip()
