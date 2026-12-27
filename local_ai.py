# local_ai.py
"""Free AI that runs on this computer. Nothing is sent to a paid service.

  Ollama          looks at the clips, picks the order, writes titles
  faster-whisper  turns speech into text

A job uses it when its engine is "mac". Everywhere else in the app the AI is
chosen by the api_key that gets passed along, so such jobs pass LOCAL_KEY.
"""

import os
import threading
import wave
from typing import Any, Dict, List, Optional

import numpy as np
import requests

LOCAL_KEY = "local-ai"          # stands in for an OpenAI key
_whisper_lock = threading.Lock()
_whisper = None


def is_local(api_key: Optional[str]) -> bool:
    return api_key == LOCAL_KEY


def url() -> str:
    host = (os.getenv("OLLAMA_HOST_URL") or "http://127.0.0.1:11434").rstrip("/")
    return host


def chat_model() -> str:
    return os.getenv("LOCAL_MODEL") or "qwen3.8:27b"


def embed_model() -> str:
    return os.getenv("LOCAL_EMBED_MODEL") or "embeddinggemma"


def whisper_model() -> str:
    return os.getenv("LOCAL_WHISPER_MODEL") or "large-v3-turbo"


# ── Is it set up? ─────────────────────────────────────────────────────────────

def has_whisper() -> bool:
    import importlib.util
    return importlib.util.find_spec("faster_whisper") is not None


def problem() -> Optional[str]:
    """What still needs doing before the free AI can run, or None if ready."""
    try:
        r = requests.get(url() + "/api/tags", timeout=3)
        r.raise_for_status()
        have = {m.get("name") or m.get("model") or "" for m in r.json().get("models") or []}
    except Exception:
        return "The Ollama app isn't running on your Mac. Open it and try again."
    for model in (chat_model(), embed_model()):
        if model not in have and f"{model}:latest" not in have:
            return f"The AI model isn't downloaded yet. On your Mac, run: ollama pull {model}"
    if not has_whisper():
        return "Speech to text isn't installed. On your Mac, run: pip install -r requirements.txt"
    return None


# ── Ollama ────────────────────────────────────────────────────────────────────

def _post(path: str, body: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    r = requests.post(url() + path, json=body, timeout=(5, timeout))
    if r.status_code >= 400:
        try:
            detail = r.json().get("error")
        except Exception:
            detail = r.text[:300]
        raise RuntimeError(f"Ollama: {detail}")
    return r.json()


def _to_ollama(message: Dict[str, Any]) -> Dict[str, Any]:
    """OpenAI-style message parts to Ollama's text plus list of images."""
    content = message["content"]
    if isinstance(content, str):
        return {"role": message["role"], "content": content}
    text = "\n".join(p["text"] for p in content if p.get("type") == "text")
    images = [p["image_url"]["url"].split(",", 1)[1] for p in content if p.get("type") == "image_url"]
    return {"role": message["role"], "content": text, "images": images}


def chat(messages: List[Dict[str, Any]], max_tokens: int, temperature: float,
         schema: Optional[dict] = None) -> str:
    """One JSON reply as text."""
    body_messages = [_to_ollama(m) for m in messages]
    # Ollama silently drops the start of a prompt that doesn't fit, so size the
    # window to this request: about 3 characters a token, plus each picture.
    chars = sum(len(m["content"]) for m in body_messages)
    images = sum(len(m.get("images") or []) for m in body_messages)
    need = chars // 3 + images * 700 + max_tokens + 512
    window = next((w for w in (8192, 16384, 32768, 65536) if w >= need), 131072)
    reply = _post("/api/chat", {
        "model": chat_model(), "messages": body_messages, "stream": False,
        "think": False, "format": schema or "json", "keep_alive": "10m",
        "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": window},
    }, timeout=1800)
    if reply.get("done_reason") == "length":
        raise RuntimeError("The AI's answer was cut off")
    return (reply.get("message") or {}).get("content") or ""


def embed(texts: List[str]) -> List[List[float]]:
    return _post("/api/embed", {"model": embed_model(), "input": texts, "keep_alive": "10m"},
                 timeout=600)["embeddings"]


# ── Speech to text ────────────────────────────────────────────────────────────

def load_whisper():
    """The speech model. Downloads itself (about 1.6 GB) the first time."""
    global _whisper
    with _whisper_lock:
        if _whisper is None:
            from faster_whisper import WhisperModel
            _whisper = WhisperModel(whisper_model(), device="cpu", compute_type="int8",
                                    cpu_threads=max(4, (os.cpu_count() or 4) - 2))
        return _whisper


def transcribe(path: str) -> Dict[str, Any]:
    """{text, segments, words} with times in seconds, like OpenAI's Whisper.
    *path* is a 16 kHz mono 16-bit WAV, as split_video_to_chunks makes them."""
    model = load_whisper()
    # Read here rather than by faster-whisper, whose own file reader breaks
    # with newer versions of the PyAV library.
    with wave.open(path, "rb") as f:
        sound = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768.0
    with _whisper_lock:
        found, _ = model.transcribe(sound, word_timestamps=True, vad_filter=True,
                                    condition_on_previous_text=False)
        segments = list(found)
    return {
        "text": " ".join(s.text.strip() for s in segments).strip(),
        "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in segments],
        "words": [{"start": w.start, "end": w.end, "word": w.word}
                  for s in segments for w in (s.words or [])],
    }
