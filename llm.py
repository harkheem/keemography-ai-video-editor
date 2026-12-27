# llm.py
"""One place for JSON chat calls, to either the paid GPT models or the free AI
on this computer.

Every editorial call in the app (looking at clips, story plan, story-fit, arc
pass, storyboard revision, titles) wants the same thing: a JSON object back.

Which AI runs is decided by the api_key: local_ai.LOCAL_KEY means the free one
(see local_ai.py), anything else is an OpenAI key.

GPT models (env):
  VISION_MODEL  looks at the clips (the most calls, and where quality shows)
  ARC_MODEL     arc pass, storyboard revisions, titles
  PLAN_MODEL    story plan and story-fit scoring
"""

import json
import os
import re
from typing import Any, Dict, List, Optional

import local_ai

DEFAULT_MODEL = "gpt-6.2-sol"
DEFAULT_VISION_MODEL = "gpt-6.3-astra"


def model_for(purpose: str) -> str:
    if purpose == "vision":
        return os.getenv("VISION_MODEL") or DEFAULT_VISION_MODEL
    if purpose == "arc":
        return os.getenv("ARC_MODEL") or DEFAULT_MODEL
    return os.getenv("PLAN_MODEL") or DEFAULT_MODEL


def is_reasoning_model(model: str) -> bool:
    """Models that think before answering: the o-series and GPT-5 onwards."""
    m = (model or "").lower()
    gpt = re.match(r"^gpt-(\d+)", m)
    return bool(re.match(r"^o\d", m)) or bool(gpt and int(gpt.group(1)) >= 5)


def chat_json(
    messages: List[Dict[str, Any]],
    api_key: str,
    purpose: str = "plan",
    max_tokens: int = 800,
    temperature: float = 0.0,
    model: Optional[str] = None,
    schema: Optional[dict] = None,
) -> Dict[str, Any]:
    """Run a JSON-mode chat completion and return the parsed object.

    Raises on transport errors or unparseable output; callers own their
    fallback behaviour. *schema* is enforced by the free AI only.
    """
    if local_ai.is_local(api_key):
        # Roomy, because it's free and some models think first even when told not to.
        return _parse(local_ai.chat(messages, max_tokens * 2 + 3000, temperature, schema))

    from openai import OpenAI  # imported lazily so tests can patch openai.OpenAI

    client = OpenAI(api_key=api_key)
    model = model or model_for(purpose)
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    if is_reasoning_model(model):
        # Hidden thinking counts against the budget, and these models reject
        # temperature and max_tokens.
        kwargs["max_completion_tokens"] = int(max_tokens * 4 + 2000)
        kwargs["reasoning_effort"] = "medium" if purpose == "arc" else "low"
    else:
        kwargs["max_tokens"] = int(max_tokens)
        kwargs["temperature"] = temperature
    response = client.chat.completions.create(**kwargs)
    return _parse(response.choices[0].message.content)


def _parse(content: Optional[str]) -> Dict[str, Any]:
    content = re.sub(r"^```[a-z]*\n?", "", (content or "").strip()).rstrip("`").strip()
    parsed = json.loads(content or "{}")
    if not isinstance(parsed, dict):
        raise ValueError("LLM returned non-object JSON")
    return parsed
