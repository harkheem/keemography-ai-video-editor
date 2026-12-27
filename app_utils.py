# app_utils.py
# Shared utilities extracted from app.py — no Streamlit dependency.
# Used by both the legacy Streamlit app and the new FastAPI backend.

import os
import re
import gc
import subprocess
import tempfile
import time
from typing import List, Optional

import local_ai


WHISPER_MAX_MB = 24  # OpenAI Whisper API limit (24 MB for safety)


# ---------------------------------------------------------------------------
# Video chunking
# ---------------------------------------------------------------------------

def split_video_to_chunks(path: str, max_mb: float = WHISPER_MAX_MB) -> List[str]:
    """
    Splits media into audio-only WAV chunks each under max_mb.
    Returns a list of temp WAV file paths ([] when the clip has no audio).
    """
    return [p for p, _ in split_video_to_chunks_with_offsets(path, max_mb)]


def split_video_to_chunks_with_offsets(path: str, max_mb: float = WHISPER_MAX_MB):
    """Like split_video_to_chunks but returns [(wav_path, start_sec)] so
    per-chunk Whisper timestamps can be shifted back into clip time."""

    def _run_ffmpeg(cmd):
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"ffmpeg failed: {e.stderr or e.stdout}")

    def _probe_duration_seconds(video_path: str) -> float:
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path,
        ]
        try:
            result = subprocess.run(probe_cmd, check=True, capture_output=True, text=True)
            return float((result.stdout or "").strip())
        except Exception as e:
            raise RuntimeError(f"Could not determine video duration with ffprobe: {e}")

    def _probe_has_audio(media_path: str) -> bool:
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            media_path,
        ]
        try:
            result = subprocess.run(probe_cmd, check=True, capture_output=True, text=True)
            return "audio" in (result.stdout or "").lower()
        except Exception:
            return False

    def _probe_format_name(media_path: str) -> str:
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=format_name",
            "-of", "default=noprint_wrappers=1:nokey=1",
            media_path,
        ]
        try:
            result = subprocess.run(probe_cmd, check=True, capture_output=True, text=True)
            return (result.stdout or "").strip().lower()
        except Exception:
            return ""

    duration = _probe_duration_seconds(path)
    if not _probe_has_audio(path):
        return []

    max_bytes = int(max_mb * 1024 * 1024)
    target_bytes = int(max_bytes * 0.90)
    est_audio_bytes_per_second = 32000.0  # PCM 16-bit mono 16 kHz WAV ≈ 32 000 B/s
    base_chunk_duration = max(15.0, min(1200.0, target_bytes / est_audio_bytes_per_second))
    out_paths = []
    start = 0.0

    while start < duration - 0.01:
        seg_dur = min(base_chunk_duration, duration - start)
        temp_path = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name

        attempt = 0
        while True:
            audio_cmd = [
                "ffmpeg", "-y",
                "-ss", f"{start:.3f}",
                "-t", f"{seg_dur:.3f}",
                "-i", path,
                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                temp_path,
            ]
            _run_ffmpeg(audio_cmd)

            produced_size = os.path.getsize(temp_path) if os.path.exists(temp_path) else 0
            fmt = _probe_format_name(temp_path)
            is_valid_wav = "wav" in fmt
            if produced_size > 2048 and produced_size <= target_bytes and is_valid_wav:
                break

            attempt += 1
            if attempt >= 6:
                raise RuntimeError(
                    f"Unable to create valid chunk after retries: {temp_path} "
                    f"({produced_size} bytes, format='{fmt}')"
                )
            seg_dur = max(0.20, seg_dur * 0.80)

        out_paths.append((temp_path, start))
        start += seg_dur

    return out_paths


# ---------------------------------------------------------------------------
# Transcription (with automatic splitting)
# ---------------------------------------------------------------------------

WHISPER_CACHE_VERSION = "whisper-1:verbose:v1"


def _field(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _whisper_chunk(client, chunk_path: str) -> dict:
    """Transcribe one WAV chunk with word + segment timestamps."""
    last_exc = None
    for attempt in range(2):
        try:
            with open(chunk_path, "rb") as f:
                return client.audio.transcriptions.create(
                    model="whisper-1",
                    file=f,
                    response_format="verbose_json",
                    timestamp_granularities=["word", "segment"],
                )
        except Exception as e:
            last_exc = e
            err = str(e).lower()
            if ("error parsing the body" in err or "invalid file format" in err) and attempt == 0:
                time.sleep(0.5)
                continue
            raise
    raise last_exc  # pragma: no cover


def transcribe_videos_with_split(
    video_paths: List[str],
    openai_api_key: Optional[str] = None,
    progress_callback=None,
) -> List[dict]:
    """
    Transcribe each video, splitting into WAV chunks if necessary.

    Returns list of dicts {path, text, segments, words}. segments/words carry
    start/end times in CLIP seconds (chunk offsets already applied) — the
    editor uses them to keep cuts out of the middle of words and to build
    J/L-cuts. Results are cached by clip content, so regenerating (or
    re-uploading the same file) never re-transcribes.
    """
    import cache

    # The free speech model is used for every job once it is installed.
    # OpenAI's whisper-1 (which it retires in February 2027) is the stand-in.
    local = local_ai.has_whisper()
    version = f"local:{local_ai.whisper_model()}:v1" if local else WHISPER_CACHE_VERSION

    results: List[dict] = []
    cached: dict = {}
    for path in video_paths:
        hit = cache.get("whisper", cache.clip_key(path, version))
        if isinstance(hit, dict) and "text" in hit:
            cached[path] = hit

    todo = [p for p in video_paths if p not in cached]
    chunk_map: dict = {}
    for path in todo:
        try:
            chunk_map[path] = split_video_to_chunks_with_offsets(path)
        except Exception as e:
            print(f"⚠️ Split failed for {path}: {repr(e)}")
            chunk_map[path] = []

    total_chunks = sum(len(c) for c in chunk_map.values()) + len(cached)
    processed = 0

    def _tick():
        if callable(progress_callback):
            try:
                progress_callback(processed, max(1, total_chunks))
            except Exception:
                pass

    if cached:
        processed += len(cached)
        print(f"[CACHE] Reusing {len(cached)} cached transcript(s)")
        _tick()

    client = None
    if todo and local:
        local_ai.load_whisper()
    elif todo:
        from openai import OpenAI
        client = OpenAI(api_key=openai_api_key)

    for path in video_paths:
        if path in cached:
            results.append({"path": path, **{k: cached[path].get(k) for k in ("text", "segments", "words")}})
            continue
        texts: List[str] = []
        segments: List[dict] = []
        words: List[dict] = []
        all_ok = True
        try:
            for chunk, offset in chunk_map.get(path, []):
                try:
                    tx = local_ai.transcribe(chunk) if local else _whisper_chunk(client, chunk)
                    texts.append(_field(tx, "text", "") or "")
                    for seg in _field(tx, "segments", None) or []:
                        segments.append({
                            "start": round(float(_field(seg, "start", 0.0)) + offset, 3),
                            "end": round(float(_field(seg, "end", 0.0)) + offset, 3),
                            "text": str(_field(seg, "text", "") or "").strip(),
                        })
                    for w in _field(tx, "words", None) or []:
                        words.append({
                            "start": round(float(_field(w, "start", 0.0)) + offset, 3),
                            "end": round(float(_field(w, "end", 0.0)) + offset, 3),
                            "word": str(_field(w, "word", "") or "").strip(),
                        })
                except Exception as e:
                    all_ok = False
                    print(f"⚠️ Transcription failed for chunk {chunk}: {repr(e)}")
                finally:
                    processed += 1
                    _tick()
                    if chunk != path:
                        try:
                            os.remove(chunk)
                        except Exception:
                            pass
        except Exception as e:
            all_ok = False
            print(f"⚠️ Transcription failed for {path}: {repr(e)}")
        entry = {"text": " ".join(t for t in texts if t).strip(), "segments": segments, "words": words}
        if all_ok:
            cache.put("whisper", cache.clip_key(path, version), entry)
        results.append({"path": path, **entry})

    return results


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def normalize_drive_dropbox(url: str) -> str:
    u = url.strip()
    import re
    m = re.search(r"https?://drive\.google\.com/file/d/([a-zA-Z0-9_-]+)", u)
    if m:
        return f"https://drive.google.com/uc?export=download&id={m.group(1)}"
    if "dropbox.com" in u:
        if "?dl=0" in u:
            return u.replace("?dl=0", "?dl=1")
        if "?dl=1" not in u:
            return u + "?dl=1"
    return u


def probe_duration_seconds(path: str) -> float:
    """Return clip duration via ffprobe; 0.0 on failure."""
    if not path or not os.path.exists(path):
        return 0.0
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path,
    ]
    try:
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        return float((res.stdout or "").strip())
    except Exception:
        return 0.0


def filter_existing(paths: List[str]):
    """Split paths into (good, bad) where good exist and are > 1 KB."""
    good, bad = [], []
    for p in paths:
        exists = os.path.exists(p)
        size = os.path.getsize(p) if exists else 0
        if exists and size > 1024:
            good.append(p)
        else:
            bad.append((p, exists, size))
    return good, bad


def normalize_to_paths(maybe_list) -> List[str]:
    """Convert scoring output (list[str|dict|tuple]) → list[str] of file paths."""
    out = []
    if not maybe_list:
        return out
    for item in maybe_list:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict) and item.get("path"):
            out.append(item["path"])
        elif isinstance(item, (list, tuple)) and item and isinstance(item[0], str):
            out.append(item[0])
    seen: set = set()
    deduped = []
    for p in out:
        if p not in seen:
            seen.add(p)
            deduped.append(p)
    return deduped
