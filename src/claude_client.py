"""
Shared Claude API client. In Databricks, pass the key in via a secret:
    api_key = dbutils.secrets.get(scope="claude-poc", key="anthropic_api_key")
Locally, falls back to the ANTHROPIC_API_KEY environment variable.
"""

import os
import re
import json
from anthropic import Anthropic

MODEL = "claude-sonnet-4-6"


def get_client(api_key: str | None = None) -> Anthropic:
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise ValueError(
            "No Anthropic API key found. Pass one explicitly, set ANTHROPIC_API_KEY, "
            "or pull from Databricks secrets with dbutils.secrets.get(...)."
        )
    return Anthropic(api_key=key)


def ask_claude(client: Anthropic, system: str, user_prompt: str, model: str = MODEL) -> str:
    response = client.messages.create(
        model=model,
        max_tokens=2000,
        system=system,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return "".join(b.text for b in response.content if b.type == "text")


def ask_claude_json(client: Anthropic, system: str, user_prompt: str, model: str = MODEL) -> dict:
    raw = ask_claude(client, system, user_prompt, model)
    cleaned = re.sub(r"^```json|^```|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    return json.loads(cleaned)
