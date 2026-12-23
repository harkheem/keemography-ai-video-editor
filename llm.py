# llm.py
"""One place for OpenAI JSON chat calls.

Every editorial LLM call in the app (story plan, story-fit, arc pass,
storyboard revision) wants the same thing: a JSON object back, with a token
budget that scales with the input, on a model that can be swapped by env var.

Model selection (env):
  ARC_MODEL    — the editorial arc pass + storyboard revisions (the most
                 important decisions in the pipeline; point this at the
                 strongest reasoning model you have access to)
  PLAN_MODEL   — story plan + story-fit scoring (cheap, batched)
Both default to gpt-4o so behaviour is unchanged without configuration.

Reasoning-family models (o-series, gpt-5*) reject `temperature` and spend
part of the completion budget on hidden reasoning, so they get no
temperature and a larger budget automatically.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional

DEFAULT_MODEL = "gpt-4o"


def model_for(purpose: str) -> str:
    if purpose == "arc":
        return os.getenv("ARC_MODEL") or DEFAULT_MODEL
    return os.getenv("PLAN_MODEL") or DEFAULT_MODEL


def is_reasoning_model(model: str) -> bool:
    m = (model or "").lower()
    return bool(re.match(r"^(o\d|gpt-5)", m))


def chat_json(
    messages: List[Dict[str, Any]],
    api_key: str,
    purpose: str = "plan",
    max_tokens: int = 800,
    temperature: float = 0.0,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Run a JSON-mode chat completion and return the parsed object.

    Raises on transport errors or unparseable output — callers own their
    fallback behaviour.
    """
    from openai import OpenAI  # imported lazily so tests can patch openai.OpenAI

    client = OpenAI(api_key=api_key)
    model = model or model_for(purpose)
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    if is_reasoning_model(model):
        # Hidden reasoning tokens count against the budget.
        kwargs["max_completion_tokens"] = int(max_tokens * 4)
    else:
        kwargs["max_tokens"] = int(max_tokens)
        kwargs["temperature"] = temperature
    response = client.chat.completions.create(**kwargs)
    choice = response.choices[0]
    content = (choice.message.content or "").strip()
    content = re.sub(r"^```[a-z]*\n?", "", content).rstrip("`").strip()
    parsed = json.loads(content or "{}")
    if not isinstance(parsed, dict):
        raise ValueError("LLM returned non-object JSON")
    return parsed
