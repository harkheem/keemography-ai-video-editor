# cache.py
"""Content-addressed disk cache for expensive per-clip analysis.

Whisper transcripts, vision analysis and local sensory probes depend only on
a clip's bytes (plus the model / prompt version that produced them), never on
the storyline or tone. Keying them by a content fingerprint means:

  * Regenerate / Edit & Regenerate skip transcription and vision entirely.
  * Re-uploading the same file (new temp path, same bytes) is still a hit.
  * Changing the story or tone only re-runs the cheap text-only passes.

Entries are small JSON files under ANALYSIS_CACHE_DIR (default
~/.cache/keemography). Writes are atomic (temp file + rename) so concurrent
analysis threads can't leave half-written entries behind.
"""

import hashlib
import json
import os
import tempfile
import threading
from typing import Any, Optional

_HEAD_TAIL_BYTES = 4 * 1024 * 1024
_fp_cache: dict = {}
_fp_lock = threading.Lock()


def cache_dir() -> str:
    d = os.getenv("ANALYSIS_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "keemography"
    )
    try:
        os.makedirs(d, exist_ok=True)
    except Exception:
        d = os.path.join(tempfile.gettempdir(), "keemography_cache")
        os.makedirs(d, exist_ok=True)
    return d


def cache_enabled() -> bool:
    return os.getenv("ANALYSIS_CACHE", "1").lower() not in ("0", "false", "no", "off")


def fingerprint(path: str) -> Optional[str]:
    """Fast content fingerprint: sha256 over size + first/last 4 MB.

    Hashing whole multi-GB clips would cost more than some of the analysis it
    saves; head + tail + exact size is unique in practice for camera footage.
    Memoized per (path, size, mtime) so repeated lookups in one job are free.
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    memo_key = (os.path.realpath(path), st.st_size, int(st.st_mtime))
    with _fp_lock:
        if memo_key in _fp_cache:
            return _fp_cache[memo_key]
    h = hashlib.sha256()
    h.update(str(st.st_size).encode())
    try:
        with open(path, "rb") as f:
            h.update(f.read(_HEAD_TAIL_BYTES))
            if st.st_size > 2 * _HEAD_TAIL_BYTES:
                f.seek(-_HEAD_TAIL_BYTES, os.SEEK_END)
                h.update(f.read(_HEAD_TAIL_BYTES))
    except OSError:
        return None
    fp = h.hexdigest()[:40]
    with _fp_lock:
        _fp_cache[memo_key] = fp
    return fp


def _entry_path(namespace: str, key: str) -> str:
    safe_ns = "".join(c for c in namespace if c.isalnum() or c in "-_.") or "misc"
    safe_key = hashlib.sha256(key.encode()).hexdigest()[:48]
    d = os.path.join(cache_dir(), safe_ns)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, safe_key + ".json")


def get(namespace: str, key: Optional[str]) -> Optional[Any]:
    if not key or not cache_enabled():
        return None
    p = _entry_path(namespace, key)
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def put(namespace: str, key: Optional[str], value: Any) -> None:
    if not key or not cache_enabled():
        return
    p = _entry_path(namespace, key)
    try:
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f)
        os.replace(tmp, p)
    except Exception as e:  # cache is best-effort, never fatal
        print(f"⚠️ [CACHE] write failed ({namespace}): {e!r}")


def clip_key(path: str, *parts: str) -> Optional[str]:
    """Cache key for a clip: content fingerprint + version/model parts."""
    fp = fingerprint(path)
    if not fp:
        return None
    return ":".join([fp, *[str(p) for p in parts]])
