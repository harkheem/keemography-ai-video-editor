# gemini_client.py
"""Thin wrapper over Gemini's video understanding with structured output.

Prefers the current `google-genai` SDK (client.files / client.models with a
JSON response schema, so replies are guaranteed-parseable objects rather than
free text we strip markdown fences from). Falls back to the deprecated
`google-generativeai` SDK when only that is installed, asking for
application/json output (no schema enforcement there).

GEMINI_MODEL selects the model (default gemini-3.8-flash; Google retired
2.5-flash for new users, which silently pushed every job onto the GPT-4o
frame fallback).
"""

import json
import os
import re
import time
from typing import Any, Dict, Optional

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
_UPLOAD_TIMEOUT_SEC = 600


def gemini_model() -> str:
    return os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL


def _redact(msg: str, api_key: Optional[str]) -> str:
    if api_key:
        msg = msg.replace(api_key, "***REDACTED***")
    return msg


def _parse_json(text: str) -> Dict[str, Any]:
    raw = (text or "").strip()
    raw = re.sub(r"^```[a-z]*\n?", "", raw).rstrip("`").strip()
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Gemini returned non-object JSON")
    return parsed


def _state_name(f: Any) -> str:
    st = getattr(f, "state", None)
    return str(getattr(st, "name", st) or "")


def _video_json_new_sdk(video_path: str, prompt: str, schema: Optional[dict],
                        api_key: str, model: str) -> Dict[str, Any]:
    from google import genai  # type: ignore
    from google.genai import types  # type: ignore

    client = genai.Client(api_key=api_key)
    uploaded = client.files.upload(file=video_path)
    try:
        deadline = time.time() + _UPLOAD_TIMEOUT_SEC
        while _state_name(uploaded) == "PROCESSING":
            if time.time() > deadline:
                raise TimeoutError("Gemini file processing timed out")
            time.sleep(1)
            uploaded = client.files.get(name=uploaded.name)
        if _state_name(uploaded) != "ACTIVE":
            raise RuntimeError(f"Gemini file not ACTIVE: {_state_name(uploaded)}")
        cfg_kwargs: Dict[str, Any] = {
            "response_mime_type": "application/json",
            "temperature": 0.0,
        }
        if schema:
            cfg_kwargs["response_json_schema"] = schema
        response = client.models.generate_content(
            model=model,
            contents=[uploaded, prompt],
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        return _parse_json(response.text or "")
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


def _video_json_legacy_sdk(video_path: str, prompt: str, api_key: str,
                           model: str) -> Dict[str, Any]:
    import google.generativeai as legacy  # type: ignore

    legacy.configure(api_key=api_key)
    gm = legacy.GenerativeModel(
        model, generation_config={"response_mime_type": "application/json", "temperature": 0.0}
    )
    video_file = legacy.upload_file(video_path)
    try:
        deadline = time.time() + _UPLOAD_TIMEOUT_SEC
        while video_file.state.name == "PROCESSING":
            if time.time() > deadline:
                raise TimeoutError("Gemini file processing timed out")
            time.sleep(1)
            video_file = legacy.get_file(video_file.name)
        if video_file.state.name != "ACTIVE":
            raise RuntimeError(f"Gemini file not ACTIVE: {video_file.state.name}")
        response = gm.generate_content([video_file, prompt])
        return _parse_json(response.text or "")
    finally:
        try:
            legacy.delete_file(video_file.name)
        except Exception:
            pass


def video_json(
    video_path: str,
    prompt: str,
    api_key: str,
    schema: Optional[dict] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Upload a video, ask `prompt`, return the JSON object reply.

    Raises RuntimeError (with the API key redacted) on any failure.
    """
    model = model or gemini_model()
    try:
        try:
            import google.genai  # type: ignore  # noqa: F401
            has_new = True
        except ImportError:
            has_new = False
        if has_new:
            return _video_json_new_sdk(video_path, prompt, schema, api_key, model)
        return _video_json_legacy_sdk(video_path, prompt, api_key, model)
    except Exception as e:
        raise RuntimeError(_redact(repr(e), api_key)) from None
