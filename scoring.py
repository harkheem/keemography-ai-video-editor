
# scoring.py
from typing import List, Dict, Optional, Sequence, Tuple
import os
import re
import json
import math
import numpy as np
import concurrent.futures

def _get_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    if explicit_key:
        return explicit_key
    return os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)

def _embed_texts(texts: Sequence[str], api_key: Optional[str]) -> np.ndarray:
    from openai import OpenAI  # lightweight
    client = OpenAI(api_key=api_key)
    clean_texts = []
    for text in texts:
        if text is None:
            clean_texts.append(" ")
            continue
        cleaned = str(text).strip()
        clean_texts.append(cleaned if cleaned else " ")
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=clean_texts,
    )
    # shape: (n, 1536)
    vecs = [np.array(d.embedding, dtype=np.float32) for d in resp.data]
    return np.vstack(vecs)

def _safe_embed_texts(texts: Sequence[str], api_key: Optional[str]) -> Optional[np.ndarray]:
    try:
        return _embed_texts(texts, api_key)
    except Exception as _e:
        print(f"⚠️ [SCORE] Embeddings unavailable ({repr(_e)}) — falling back to keyword matching")
        return None

# ---------------------------------------------------------------------------
# Visual analysis helpers (GPT-4o vision)
# ---------------------------------------------------------------------------

def _sample_frames_ffmpeg(
    video_path: str, max_frames: int = 6
) -> List[Tuple[str, float]]:
    """
    Smart frame sampling in three layers, now returning (base64, timestamp_sec)
    tuples so callers can tell GPT-4o *when* each frame occurs in the clip.

    1. Scene-change keyframes + showinfo timestamps — ffmpeg marks frames where
       the image changes dramatically and stderr gives their exact pts_time.
    2. Thumbnail frame — sharpest / most detail-rich frame (at ~midpoint ts).
    3. Evenly-spaced fallback with exact known timestamps.

    Returns up to max_frames (b64, timestamp_sec) tuples.
    """
    import subprocess
    import tempfile
    import glob
    import base64

    if not video_path or not os.path.exists(video_path):
        return []

    # ── probe duration ────────────────────────────────────────────────────
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            capture_output=True, text=True, check=True,
        )
        duration = float((probe.stdout or "0").strip() or "0")
    except Exception:
        return []
    if duration < 0.5:
        return []

    frames_with_ts: List[Tuple[str, float]] = []
    tmpdir = tempfile.mkdtemp()

    # ── layer 1: scene-change keyframes with timestamps via showinfo ──────
    # showinfo writes pts_time to stderr; parse it to recover exact timestamps.
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-i", video_path,
                "-vf", "select='gt(scene,0.30)',showinfo,scale=320:-1",
                "-vsync", "0", "-q:v", "4",
                "-frames:v", str(max_frames),
                os.path.join(tmpdir, "scene_%04d.jpg"),
            ],
            capture_output=True, text=True,
        )
        # Parse pts_time values from showinfo stderr lines.
        # Example line: [Parsed_showinfo_1 @ ...] n:   0 pts: ... pts_time:1.2833
        scene_ts: List[float] = [
            float(m.group(1))
            for m in re.finditer(r"pts_time:(\d+\.?\d*)", proc.stderr or "")
        ]
        scene_files = sorted(glob.glob(os.path.join(tmpdir, "scene_*.jpg")))
        for idx, fpath in enumerate(scene_files):
            try:
                if os.path.getsize(fpath) > 200:
                    with open(fpath, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode("utf-8")
                    # Use parsed timestamp if available, else linear estimate
                    ts = scene_ts[idx] if idx < len(scene_ts) else duration * (idx + 0.5) / max(1, len(scene_files))
                    frames_with_ts.append((b64, round(ts, 3)))
            except Exception:
                pass
            finally:
                try:
                    os.remove(fpath)
                except Exception:
                    pass
    except Exception:
        pass

    # ── layer 2: thumbnail (sharpest frame, approx middle of clip) ────────
    try:
        thumb_path = os.path.join(tmpdir, "thumb.jpg")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", video_path,
                "-vf", "thumbnail=n=30,scale=320:-1",
                "-frames:v", "1", "-q:v", "3",
                thumb_path,
            ],
            capture_output=True, check=True,
        )
        if os.path.exists(thumb_path) and os.path.getsize(thumb_path) > 200:
            with open(thumb_path, "rb") as f:
                thumb_b64 = base64.b64encode(f.read()).decode("utf-8")
            thumb_ts = round(duration * 0.5, 3)
            existing_b64 = {fw[0] for fw in frames_with_ts}
            if thumb_b64 not in existing_b64:
                frames_with_ts.insert(0, (thumb_b64, thumb_ts))
        try:
            os.remove(thumb_path)
        except Exception:
            pass
    except Exception:
        pass

    # ── layer 3: evenly-spaced fallback (exact timestamps) ───────────────
    if len(frames_with_ts) < 2:
        frames_with_ts = []
        n_even = min(max_frames, 5)
        for i in range(n_even):
            t = duration * (i + 0.5) / n_even
            tmp_f = os.path.join(tmpdir, f"even_{i:04d}.jpg")
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-ss", f"{t:.3f}", "-i", video_path,
                     "-vframes", "1", "-q:v", "5", "-vf", "scale=320:-1", tmp_f],
                    capture_output=True, check=True,
                )
                if os.path.exists(tmp_f) and os.path.getsize(tmp_f) > 100:
                    with open(tmp_f, "rb") as f:
                        frames_with_ts.append((base64.b64encode(f.read()).decode("utf-8"), round(t, 3)))
            except Exception:
                pass
            finally:
                try:
                    os.remove(tmp_f)
                except Exception:
                    pass

    # cleanup tmpdir
    try:
        os.rmdir(tmpdir)
    except Exception:
        pass

    # Sort by timestamp so GPT-4o sees frames in temporal order.
    frames_with_ts.sort(key=lambda x: x[1])
    return frames_with_ts[:max_frames]


_VISUAL_DEFAULT: Dict = {
    "description": "",
    "shot_type": "unknown",
    "emotion": "neutral",
    "visual_score": 0.5,
    "visual_quality": 0.5,     # aesthetics only (sharpness, composition, light)
    "story_relevance": 0.5,    # semantic fit to the storyline, per vision model
    "narrative_role": "development",
    "best_moment_sec": None,
    "emotional_peak_sec": None,  # grounded timestamp of visible/audible emotion peak
    "trim_start_sec": None,
    "trim_end_sec": None,
    "motion": None,            # mean inter-frame luma difference (sensory)
    "audio_energy": None,      # mean RMS energy of the clip's own audio
    "face_ratio": None,        # fraction of sampled frames containing a face
    "vis_sig": None,           # 24-dim colour histogram for scene similarity
    "face_center": None,       # median [x, y] of detected faces — reframing focus
    "tags": [],                # vision keywords — lexical matching for silent clips
    "moments": [],             # distinct usable shots inside the clip (timeline order)
    "speech_segments": [],     # Gemini transcript (TRANSCRIBER=gemini only)
    "analyzed": False,         # True once a vision model actually described the clip
    "segments": [],   # alias of moments when 2+ exist (editor multi-window expansion)
}


def _visual_default() -> Dict:
    """Fresh default meta — dict(_VISUAL_DEFAULT) shared one mutable segments
    list across every fallback clip; this returns an independent copy."""
    d = dict(_VISUAL_DEFAULT)
    for k in ("segments", "moments", "tags", "speech_segments"):
        d[k] = []
    return d


def _audio_energy_profile(video_path: str) -> Optional[Dict]:
    """
    Extract audio energy profile from a clip using librosa.
    Returns a dict with peak_energy_sec, avg_energy, and a label (high/medium/low).
    Used to pass audio context to vision models alongside frames.
    """
    try:
        import subprocess
        import tempfile
        import librosa  # type: ignore

        # Extract mono audio to a temp wav
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = tmp.name
        subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "22050",
             "-c:a", "pcm_s16le", tmp_wav],
            capture_output=True, check=True,
        )
        y, sr = librosa.load(tmp_wav, sr=22050, mono=True)
        try:
            os.remove(tmp_wav)
        except Exception:
            pass

        rms = librosa.feature.rms(y=y)[0]
        times = librosa.frames_to_time(range(len(rms)), sr=sr)
        avg_energy = float(np.mean(rms))
        peak_idx = int(np.argmax(rms))
        peak_sec = float(times[peak_idx])

        if avg_energy > 0.05:
            label = "high"
        elif avg_energy > 0.015:
            label = "medium"
        else:
            label = "low"

        return {
            "peak_energy_sec": round(peak_sec, 2),
            "avg_energy": round(avg_energy, 4),
            "energy_label": label,
        }
    except Exception:
        return None


def _motion_profile(video_path: str) -> Optional[float]:
    """Mean inter-frame luma difference (0-1) — how much the image moves.

    One ffmpeg pass: sample 2 fps at 160px, tblend difference between
    consecutive frames, signalstats reports the mean luma (YAVG) of each
    difference frame. High = action/camera movement, low = static shot.
    """
    import subprocess
    try:
        proc = subprocess.run(
            ["ffmpeg", "-i", video_path,
             "-vf", "fps=2,scale=160:-2,tblend=all_mode=difference,signalstats,"
                    "metadata=print:key=lavfi.signalstats.YAVG:file=-",
             "-f", "null", "-"],
            capture_output=True, text=True, timeout=60,
        )
        vals = [float(m.group(1))
                for m in re.finditer(r"lavfi\.signalstats\.YAVG=(\d+\.?\d*)", proc.stdout or "")]
        if len(vals) < 2:
            return None
        # First frame diffs against black — skip it. Normalise: YAVG of ~25+
        # on a difference frame is already vigorous motion.
        return round(min(1.0, float(np.mean(vals[1:])) / 25.0), 4)
    except Exception:
        return None


def _extract_tiny_frames(video_path: str, duration: float, n: int = 3,
                         w: int = 48, h: int = 27) -> List[np.ndarray]:
    """n small RGB frames, evenly spaced — shared by face + signature probes."""
    import subprocess
    frames = []
    for i in range(n):
        t = max(0.0, duration * (i + 0.5) / n)
        try:
            proc = subprocess.run(
                ["ffmpeg", "-ss", f"{t:.2f}", "-i", video_path,
                 "-vframes", "1", "-vf", f"scale={w}:{h}",
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                capture_output=True, timeout=30,
            )
            if len(proc.stdout) == w * h * 3:
                frames.append(np.frombuffer(proc.stdout, dtype=np.uint8).reshape(h, w, 3))
        except Exception:
            pass
    return frames


def _face_profile(video_path: str, duration: float) -> Optional[float]:
    """Fraction of sampled frames containing a detectable face (0-1).

    Uses OpenCV's Haar cascade when available; returns None (signal unused)
    when opencv isn't installed — scoring degrades gracefully.
    """
    try:
        import cv2  # type: ignore
    except ImportError:
        return None
    try:
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if cascade.empty():
            return None
        frames = _extract_tiny_frames(video_path, duration, n=4, w=256, h=144)
        if not frames:
            return None
        hits = 0
        for f in frames:
            gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
            gray = cv2.equalizeHist(gray)
            # Strict-ish params: Haar happily hallucinates faces in busy
            # texture; requiring more neighbor votes + a meaningful minimum
            # size keeps the signal usable at its small scoring weight.
            faces = cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=7,
                                             minSize=(28, 28))
            if len(faces) > 0:
                hits += 1
        return round(hits / len(frames), 3)
    except Exception:
        return None


def _visual_signature(video_path: str, duration: float) -> Optional[List[float]]:
    """24-dim colour histogram (8 bins × RGB) averaged over 3 tiny frames.

    Cheap scene fingerprint: two clips of the same location/lighting have
    cosine similarity near 1.0 even when their transcripts are empty."""
    frames = _extract_tiny_frames(video_path, duration, n=3)
    if not frames:
        return None
    hists = []
    for f in frames:
        h = [np.histogram(f[:, :, c], bins=8, range=(0, 255))[0] for c in range(3)]
        hists.append(np.concatenate(h).astype(np.float32))
    sig = np.mean(hists, axis=0)
    norm = float(np.linalg.norm(sig))
    if norm <= 0:
        return None
    return [round(float(v), 5) for v in (sig / norm)]


def _face_stats(video_path: str, duration: float) -> Tuple[Optional[float], Optional[List[float]]]:
    """(face_ratio, face_center) from 6 evenly spaced frames.

    face_ratio  — fraction of sampled frames with a detectable face (0-1)
    face_center — median [x, y] (0-1, frame-relative) of the largest face per
                  frame; steers reframing crops (9:16 from landscape, mixed
                  orientation canvases) toward the subject instead of the
                  geometric centre. None when no face is found.
    """
    try:
        import cv2  # type: ignore
    except ImportError:
        return None, None
    try:
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if cascade.empty():
            return None, None
        fw, fh = 256, 144
        frames = _extract_tiny_frames(video_path, duration, n=6, w=fw, h=fh)
        if not frames:
            return None, None
        hits = 0
        centers: List[Tuple[float, float]] = []
        for f in frames:
            gray = cv2.equalizeHist(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY))
            faces = cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=7,
                                             minSize=(28, 28))
            if len(faces) > 0:
                hits += 1
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                centers.append(((x + w / 2) / fw, (y + h / 2) / fh))
        ratio = round(hits / len(frames), 3)
        center = None
        if centers:
            center = [round(float(np.median([c[0] for c in centers])), 3),
                      round(float(np.median([c[1] for c in centers])), 3)]
        return ratio, center
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# Story-agnostic vision analysis (cacheable by clip content)
# ---------------------------------------------------------------------------
# The vision models describe WHAT IS IN the clip — shots, emotion, quality,
# grounded timestamps, distinct moments — without seeing the storyline. That
# makes the expensive per-clip call cacheable across stories and tones, and
# moves "how well does this fit the story" into _story_fit_pass, which sees
# ALL clips at once and can score them against each other instead of in
# isolation.

VISION_PROMPT_VERSION = "v3"
SENSORY_VERSION = "sensory-v2"
_SHOT_TYPES = ["close_up", "medium", "wide", "extreme_wide", "action",
               "talking_head", "product", "landscape", "broll"]
_EMOTIONS = ["exciting", "calm", "tense", "happy", "sad", "inspiring", "neutral", "dramatic"]
_ROLES = ["hook", "development", "turn", "payoff", "broll"]


def _vision_schema(with_speech: bool) -> dict:
    moment = {
        "type": "object",
        "properties": {
            "start_sec": {"type": "number"},
            "end_sec": {"type": "number"},
            "shot_type": {"type": "string", "enum": _SHOT_TYPES},
            "emotion": {"type": "string", "enum": _EMOTIONS},
            "visual_score": {"type": "number"},
            "description": {"type": "string"},
        },
        "required": ["start_sec", "end_sec", "shot_type", "emotion", "visual_score", "description"],
    }
    props = {
        "description": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "shot_type": {"type": "string", "enum": _SHOT_TYPES},
        "emotion": {"type": "string", "enum": _EMOTIONS},
        "visual_quality": {"type": "number"},
        "best_moment_sec": {"type": "number"},
        "emotional_peak_sec": {"type": "number"},
        "trim_start_sec": {"type": "number"},
        "trim_end_sec": {"type": "number"},
        "moments": {"type": "array", "items": moment},
    }
    required = ["description", "tags", "shot_type", "emotion", "visual_quality",
                "best_moment_sec", "emotional_peak_sec", "trim_start_sec", "trim_end_sec", "moments"]
    if with_speech:
        props["speech"] = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"start": {"type": "number"}, "end": {"type": "number"},
                               "text": {"type": "string"}},
                "required": ["start", "end", "text"],
            },
        }
        required.append("speech")
    return {"type": "object", "properties": props, "required": required}


def _vision_instructions(clip_duration: float, sensory_hint: str, audio_hint: str,
                         with_speech: bool, frames_only: bool = False) -> str:
    d = round(clip_duration, 1)
    lines = [
        f"You are a professional cinematographer logging a {d}s raw clip for an editor.",
        audio_hint + sensory_hint,
        ("You are given timestamped still frames from the clip (no motion or audio)."
         if frames_only else
         "Watch the full clip including motion, pacing, audio and visual quality."),
        f"ALL timestamps are seconds from clip start, within [0.0, {d}].",
        "Fields:",
        "- description: 1-2 sentences, concrete: who/what, action, setting, light.",
        "- tags: 3-8 lowercase keywords (subjects, actions, places, objects).",
        "- shot_type / emotion: dominant values for the whole clip.",
        "- visual_quality 0-1: sharpness, exposure, composition, stability.",
        "- best_moment_sec: the single most striking moment you actually saw.",
        "- emotional_peak_sec: when emotion visibly/audibly peaks (laughter, tears, cheer, kiss); -1 if none.",
        "- trim_start_sec / trim_end_sec: the best usable window — enter on a natural start "
        "(action begins, look up, door opens), exit when the action or line completes.",
        "- moments: the clip's distinct usable shots in timeline order. Clips under 8s: at most one. "
        "Longer clips: every genuinely distinct usable section (1.5-10s each, up to 4), "
        "skipping shaky, blurry or dead footage. visual_score 0-1 each.",
    ]
    if with_speech:
        lines.append("- speech: every spoken sentence with start/end seconds and verbatim text; [] if none.")
    lines.append("Return only the JSON object.")
    return "\n".join(l for l in lines if l)


def _parse_vision_result(parsed: Dict, clip_duration: float) -> Dict:
    """Validate/clamp a vision model reply into the internal metadata shape."""
    def _f(v) -> Optional[float]:
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    def _clamp(v: Optional[float]) -> Optional[float]:
        if v is None or v < 0:
            return None
        return max(0.0, min(clip_duration, v)) if clip_duration > 0 else v

    vq = max(0.0, min(1.0, _f(parsed.get("visual_quality")) or 0.5))
    bm = _clamp(_f(parsed.get("best_moment_sec")))
    ep = _clamp(_f(parsed.get("emotional_peak_sec")))
    ts, te = _clamp(_f(parsed.get("trim_start_sec"))), _clamp(_f(parsed.get("trim_end_sec")))
    if ts is None or te is None or te - ts < 1.0:
        ts = te = None

    moments = []
    for seg in (parsed.get("moments") or parsed.get("segments") or [])[:4]:
        if not isinstance(seg, dict):
            continue
        s, e = _clamp(_f(seg.get("start_sec"))), _clamp(_f(seg.get("end_sec")))
        if s is None or e is None or e - s < 1.5:
            continue
        moments.append({
            "start_sec": round(s, 3),
            "end_sec": round(e, 3),
            "best_moment_sec": round((s + e) / 2, 3),
            "shot_type": str(seg.get("shot_type") or parsed.get("shot_type") or "unknown"),
            "emotion": str(seg.get("emotion") or parsed.get("emotion") or "neutral"),
            "narrative_role": str(seg.get("narrative_role") or "development"),
            "visual_score": max(0.0, min(1.0, _f(seg.get("visual_score")) or 0.5)),
            "description": str(seg.get("description") or ""),
        })
    moments.sort(key=lambda m: m["start_sec"])

    speech_segments = []
    for sp in parsed.get("speech") or []:
        if not isinstance(sp, dict):
            continue
        s, e = _clamp(_f(sp.get("start"))), _clamp(_f(sp.get("end")))
        if s is None or e is None or e <= s:
            continue
        speech_segments.append({"start": round(s, 3), "end": round(e, 3),
                                "text": str(sp.get("text") or "").strip()})

    tags = [str(t).strip().lower() for t in (parsed.get("tags") or []) if str(t).strip()][:8]
    return {
        "description": str(parsed.get("description") or ""),
        "tags": tags,
        "shot_type": str(parsed.get("shot_type") or "unknown"),
        "emotion": str(parsed.get("emotion") or "neutral"),
        "visual_quality": round(vq, 4),
        "best_moment_sec": bm,
        "emotional_peak_sec": ep,
        "trim_start_sec": ts,
        "trim_end_sec": te,
        "moments": moments,
        "speech_segments": speech_segments,
        "analyzed": True,
    }


def _hints(audio_profile: Optional[Dict], sensory: Optional[Dict]) -> Tuple[str, str]:
    audio_hint = ""
    if audio_profile:
        audio_hint = (f"Measured audio: energy={audio_profile.get('energy_label')}, "
                      f"loudest at {audio_profile.get('peak_energy_sec')}s.\n")
    parts = []
    if sensory:
        if sensory.get("motion") is not None:
            parts.append(f"measured motion {sensory['motion']:.2f}/1.0")
        if sensory.get("face_ratio") is not None:
            parts.append(f"faces in {int(sensory['face_ratio'] * 100)}% of sampled frames")
    sensory_hint = ("Local sensor readings: " + ", ".join(parts) + ".\n") if parts else ""
    return audio_hint, sensory_hint


def _describe_clip_visually_gemini(
    video_path: str,
    clip_duration: float,
    google_api_key: str,
    audio_profile: Optional[Dict] = None,
    sensory: Optional[Dict] = None,
    with_speech: bool = False,
) -> Optional[Dict]:
    """PRIMARY path: Gemini watches the actual video (motion + audio), returns
    schema-enforced JSON with grounded timestamps. None on failure."""
    from gemini_client import video_json
    audio_hint, sensory_hint = _hints(audio_profile, sensory)
    prompt = _vision_instructions(clip_duration, sensory_hint, audio_hint, with_speech)
    try:
        parsed = video_json(video_path, prompt, google_api_key, schema=_vision_schema(with_speech))
        return _parse_vision_result(parsed, clip_duration)
    except Exception as e:
        print(f"⚠️ [GEMINI] Analysis failed for {os.path.basename(video_path)}: {e}")
        return None


def _describe_clip_visually(
    frames_with_ts: List[Tuple[str, float]],
    clip_duration: float,
    api_key: str,
    audio_profile: Optional[Dict] = None,
    sensory: Optional[Dict] = None,
) -> Optional[Dict]:
    """FALLBACK path: GPT-4o on timestamped stills (no motion/audio awareness;
    timestamps are estimates between frames). None on failure."""
    if not frames_with_ts or not api_key:
        return None
    try:
        from llm import chat_json
        audio_hint, sensory_hint = _hints(audio_profile, sensory)
        frame_index = ", ".join(f"frame_{i+1} @ {ts:.2f}s" for i, (_, ts) in enumerate(frames_with_ts[:8]))
        text = (_vision_instructions(clip_duration, sensory_hint, audio_hint, False, frames_only=True)
                + f"\nFrame index: {frame_index}\nJSON keys: "
                + ", ".join(_vision_schema(False)["required"]))
        content: List[Dict] = [{"type": "text", "text": text}]
        for b64, _ in frames_with_ts[:8]:
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}})
        parsed = chat_json(
            [{"role": "system", "content": "You are a professional cinematographer. Output strict JSON only."},
             {"role": "user", "content": content}],
            api_key=api_key, purpose="vision", max_tokens=900, model="gpt-4o",
        )
        return _parse_vision_result(parsed, clip_duration)
    except Exception as e:
        print(f"⚠️ [GPT4V] Analysis failed: {e!r}")
        return None


def _probe_duration_ffprobe(path: str) -> float:
    import subprocess
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, check=True,
        )
        return float((out.stdout or "0").strip() or "0")
    except Exception:
        return 0.0


def _sensory_probe(path: str) -> Dict:
    """Local, zero-API-cost signals. Cached by clip content."""
    import cache
    key = cache.clip_key(path, SENSORY_VERSION)
    hit = cache.get("sensory", key)
    if isinstance(hit, dict) and "duration_sec" in hit:
        return hit
    dur = _probe_duration_ffprobe(path)
    audio_profile = _audio_energy_profile(path)
    face_ratio, face_center = _face_stats(path, dur)
    res = {
        "duration_sec": dur,
        "audio_profile": audio_profile,
        "audio_energy": (audio_profile or {}).get("avg_energy"),
        "motion": _motion_profile(path),
        "face_ratio": face_ratio,
        "face_center": face_center,
        "vis_sig": _visual_signature(path, dur),
    }
    if dur > 0:
        cache.put("sensory", key, res)
    return res


def _vision_workers() -> int:
    try:
        return max(1, min(16, int(os.getenv("VISION_WORKERS", "4"))))
    except ValueError:
        return 4


def _score_clips_visually(
    transcriptions: List[Dict],
    api_key: Optional[str],
    max_workers: Optional[int] = None,
    progress_callback: Optional[callable] = None,  # (done, total, clip_name)
    vision_mode: str = "auto",   # "auto" | "gemini" | "gpt4o" (A/B uses forced modes)
    with_speech: bool = False,   # ask Gemini for timestamped speech (TRANSCRIBER=gemini)
) -> Tuple[Dict[str, Dict], int]:
    """Analyse every clip (sensory probes + vision), concurrently, with cache.

    Returns ({path: meta}, failed_count). meta is story-agnostic; story fit
    is added afterwards by _story_fit_pass.
    """
    import cache
    from gemini_client import gemini_model

    google_api_key = os.getenv("GOOGLE_API_KEY")

    def _analyse(t: Dict) -> Tuple[str, Dict, bool]:
        path = t.get("path", "")
        if not path or not os.path.exists(path):
            return path, _visual_default(), False
        sensory = _sensory_probe(path)
        clip_dur = float(sensory.get("duration_sec") or 0.0)
        hints = {"motion": sensory.get("motion"), "face_ratio": sensory.get("face_ratio")}
        result: Optional[Dict] = None

        use_gemini = bool(google_api_key) and vision_mode in ("auto", "gemini")
        if use_gemini:
            key = cache.clip_key(path, "gemini", gemini_model(), VISION_PROMPT_VERSION,
                                 "speech" if with_speech else "nospeech")
            result = cache.get("vision", key)
            if not isinstance(result, dict):
                result = _describe_clip_visually_gemini(
                    path, clip_dur, google_api_key, sensory.get("audio_profile"), hints, with_speech)
                if result:
                    cache.put("vision", key, result)
        if result is None and (vision_mode != "gemini" or not google_api_key):
            key = cache.clip_key(path, "gpt4o", VISION_PROMPT_VERSION)
            result = cache.get("vision", key)
            if not isinstance(result, dict):
                frames = _sample_frames_ffmpeg(path, max_frames=8 if clip_dur > 15 else 6)
                result = _describe_clip_visually(frames, clip_dur, api_key or "",
                                                 sensory.get("audio_profile"), hints)
                if result:
                    cache.put("vision", key, result)

        ok = result is not None
        meta = _visual_default()
        if result:
            meta.update(result)
        meta["segments"] = meta.get("moments") or []
        for k in ("duration_sec", "audio_energy", "motion", "face_ratio", "face_center", "vis_sig"):
            meta[k] = sensory.get(k)
        return path, meta, ok

    results: Dict[str, Dict] = {}
    total = len(transcriptions)
    done = 0
    failed = 0
    workers = max_workers or _vision_workers()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_analyse, t): t for t in transcriptions}
        for fut in concurrent.futures.as_completed(futures):
            try:
                path, meta, ok = fut.result()
                if not ok:
                    failed += 1
            except Exception as exc:
                path = futures[fut].get("path", "")
                print(f"⚠️ [VISION] Thread failed for {os.path.basename(path)}: {exc!r}")
                meta = _visual_default()
                failed += 1
            if path:
                results[path] = meta
            done += 1
            if callable(progress_callback):
                try:
                    progress_callback(done, total, os.path.basename(path) if path else f"clip {done}")
                except Exception:
                    pass
    return results, failed


def _story_fit_pass(
    story: str,
    beats: List[str],
    tone: str,
    clips: List[Dict],   # [{id, description, tags, shot, emotion, speech, seconds, moments}]
    api_key: Optional[str],
    batch_size: int = 40,
) -> Dict[int, Dict]:
    """Judge every clip's story relevance and narrative role TOGETHER.

    Scoring clips one at a time (the old per-clip vision prompt) gives
    uncalibrated, clustered numbers; seeing the whole set lets the model
    spread relevance across 0-1 and reserve "hook"/"payoff" for the clips
    that truly are the best openers/closers. Returns {id: {relevance, role}}.
    """
    if not api_key or not clips:
        return {}
    from llm import chat_json
    out: Dict[int, Dict] = {}
    for b in range(0, len(clips), batch_size):
        batch = clips[b:b + batch_size]
        payload = {
            "task": ("Rate how well each clip serves this story, relative to the other clips, "
                     "and assign each a narrative role."),
            "story": (story or "")[:1200],
            "beats": beats[:8],
            "tone": tone or "cinematic",
            "clips": batch,
            "rules": [
                "relevance 0-1, comparative: use the full range — the best fits ~0.9+, unrelated ~0.1.",
                "role: hook (strong opener), development, turn (pivot/reveal), payoff (emotional close), "
                "broll (connective context). Only a few clips should be hook or payoff.",
                "Judge from description, tags, speech and moments; speech that states the story matters most.",
            ],
            "format": {"clips": [{"id": "int", "relevance": "float", "role": "|".join(_ROLES)}]},
        }
        try:
            parsed = chat_json(
                [{"role": "system", "content": "You are a senior story editor. Output strict JSON only."},
                 {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                api_key=api_key, purpose="plan", max_tokens=200 + 40 * len(batch),
            )
            for item in parsed.get("clips") or []:
                try:
                    cid = int(item.get("id"))
                    rel = max(0.0, min(1.0, float(item.get("relevance"))))
                except (TypeError, ValueError, AttributeError):
                    continue
                role = str(item.get("role") or "development").lower()
                out[cid] = {"relevance": rel, "role": role if role in _ROLES else "development"}
        except Exception as e:
            print(f"⚠️ [STORY-FIT] batch failed: {e!r}")
    return out



# ---------------------------------------------------------------------------
# Shot continuity checker + auto-repair
# ---------------------------------------------------------------------------

# Cinematographic shot-size hierarchy: 0=widest, 5=tightest
_SHOT_RANK: Dict[str, int] = {
    "extreme_wide": 0,
    "landscape":    1,
    "wide":         2,
    "medium":       3,
    "broll":        3,  # broll is size-neutral
    "product":      3,
    "action":       3,  # action is size-neutral
    "talking_head": 4,
    "close_up":     5,
    "unknown":      3,
}

# Which pairs make for a jarring cut (beyond the hierarchy jump)
_JARRING_PAIRS = {
    ("close_up",     "close_up"),      # same tight framing, different subjects = jump cut
    ("extreme_wide", "close_up"),      # spatial disorientation
    ("close_up",     "extreme_wide"),
    ("talking_head",  "talking_head"), # 180° rule risk if not same convo
}


def _is_jarring_cut(shot_a: str, shot_b: str) -> bool:
    """Return True if cutting directly from shot_a to shot_b violates shot grammar."""
    a = (shot_a or "unknown").lower()
    b = (shot_b or "unknown").lower()
    if (a, b) in _JARRING_PAIRS or (b, a) in _JARRING_PAIRS:
        return True
    rank_a = _SHOT_RANK.get(a, 3)
    rank_b = _SHOT_RANK.get(b, 3)
    return abs(rank_a - rank_b) >= 3


def _fix_shot_continuity(
    ordered: List[Dict],
    full_pool: List[Dict],
    max_fixes: int = 4,
    cost_of: Optional[callable] = None,   # clip dict → planned screen-time (sec)
    budget_sec: Optional[float] = None,   # planned duration cap for the whole edit
    protect_ends: bool = False,           # never swap out the closing clip (arc pass chose it)
) -> List[Dict]:
    """
    Walk the ordered clip list and repair jarring consecutive cuts.

    Strategy:
    A) Insert a broll/neutral clip from the unused pool between the jarring pair
       — only if the insert still fits within budget_sec (duration-budget-neutral).
    B) If no broll is available (or budget is exhausted), swap the second clip in
       the pair for the highest-scored unused clip whose shot_type is compatible
       with the first. Swaps trade one clip for another, so the budget is safe.
    C) If neither fix is possible, leave the pair unchanged (don't make it worse).

    Only performs up to max_fixes repairs to avoid thrashing the edit.
    """
    if len(ordered) < 2:
        return ordered

    used_paths = {d["path"] for d in ordered}
    # Build a pool of clips not already in the edit, sorted by visual score desc
    unused = sorted(
        [d for d in full_pool if d.get("path") and d["path"] not in used_paths],
        key=lambda d: d.get("visual_score", 0.5),
        reverse=True,
    )

    result = list(ordered)
    planned_total = sum(cost_of(d) for d in result) if cost_of else 0.0
    fixes = 0
    i = 0
    while i < len(result) - 1 and fixes < max_fixes:
        shot_a = result[i].get("shot_type", "unknown")
        shot_b = result[i + 1].get("shot_type", "unknown")

        if not _is_jarring_cut(shot_a, shot_b):
            i += 1
            continue

        # Strategy A: find an unused broll/neutral buffer clip.
        # Skipped entirely when the planned duration budget is already spent —
        # an insert would push the edit past the user's target length.
        buffer = None
        _budget_allows_insert = True
        if cost_of and budget_sec is not None:
            _budget_allows_insert = planned_total < budget_sec
        if _budget_allows_insert:
            for idx, candidate in enumerate(unused):
                cshot = (candidate.get("shot_type") or "unknown").lower()
                if cshot in ("broll", "medium", "wide", "action", "product"):
                    if not _is_jarring_cut(shot_a, cshot) and not _is_jarring_cut(cshot, shot_b):
                        buffer = unused.pop(idx)
                        break

        if buffer:
            buffer["narrative_role"] = "broll"  # mark as buffer
            result.insert(i + 1, buffer)
            if cost_of:
                planned_total += cost_of(buffer)
            fixes += 1
            i += 2  # skip the inserted clip and the next pair
            continue

        # Strategy B: swap result[i+1] for a compatible unused clip at same beat.
        # When the arc pass chose the closer deliberately, leave it alone.
        if protect_ends and i + 1 == len(result) - 1:
            i += 1
            continue
        target_rank = _SHOT_RANK.get(shot_a.lower(), 3)
        swap = None
        for idx, candidate in enumerate(unused):
            cshot = (candidate.get("shot_type") or "unknown").lower()
            crank = _SHOT_RANK.get(cshot, 3)
            if abs(crank - target_rank) < 3 and (shot_a.lower(), cshot) not in _JARRING_PAIRS:
                swap = unused.pop(idx)
                break

        if swap:
            old = result[i + 1]
            # preserve narrative_role of the original clip
            swap["narrative_role"] = old.get("narrative_role", swap.get("narrative_role", "development"))
            result[i + 1] = swap
            # put the swapped-out clip back into unused for potential later use
            unused.append(old)
            if cost_of:
                planned_total += cost_of(swap) - cost_of(old)
            fixes += 1

        i += 1

    return result


# ---------------------------------------------------------------------------

def _split_story_into_segments(story: str) -> List[str]:
    parts = re.split(r"[\n\.!?;:]+", story or "")
    segments = [p.strip() for p in parts if p and len(p.strip()) > 3]
    if not segments:
        base = (story or "").strip() or "general video"
        return [base, base, base]
    # Single-sentence story: synthesize 3 variants so beat matching has surface area
    if len(segments) == 1:
        return [segments[0], segments[0], segments[0]]
    return segments[:8]

def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9']+", (text or "").lower())

def _auto_keywords(story: str) -> set[str]:
    stop = {
        "the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "for", "with",
        "is", "are", "was", "were", "be", "been", "being", "that", "this", "it", "as",
        "at", "by", "from", "i", "you", "we", "they", "he", "she", "them", "our", "your"
    }
    toks = [t for t in _tokenize(story) if len(t) >= 4 and t not in stop]
    if not toks:
        return set()
    freq = {}
    for token in toks:
        freq[token] = freq.get(token, 0) + 1
    return {k for k, _ in sorted(freq.items(), key=lambda kv: kv[1], reverse=True)[:12]}

def _text_quality(text: str) -> float:
    t = (text or "").strip()
    if not t:
        return 0.0
    chars = len(t)
    alpha = sum(ch.isalpha() for ch in t)
    tokens = _tokenize(t)
    uniq = len(set(tokens))
    alpha_ratio = alpha / max(1, chars)
    length_score = min(1.0, chars / 80.0)
    diversity = min(1.0, uniq / max(1, len(tokens)))
    return float(max(0.0, min(1.0, 0.5 * length_score + 0.3 * alpha_ratio + 0.2 * diversity)))

def _lexical_overlap(text: str, keywords: set[str]) -> float:
    if not keywords:
        return 0.0
    tokens = set(_tokenize(text))
    if not tokens:
        return 0.0
    matches = len(tokens.intersection(keywords))
    return matches / max(1, len(keywords))

def _mmr_select(
    indices: List[int],
    rel_scores: np.ndarray,
    embeds: np.ndarray,
    k: int,
    lam: float = 0.78,
    shot_types: Optional[List[str]] = None,
    costs: Optional[List[float]] = None,
    budget_sec: Optional[float] = None,
    min_count: int = 1,
    vis_sigs: Optional[List[Optional[List[float]]]] = None,
    text_empty: Optional[List[bool]] = None,
) -> List[int]:
    """Maximal Marginal Relevance with optional shot-type diversity penalty
    and an optional duration budget.

    shot_types, when provided, must be indexed 1:1 with rel_scores/embeds.
    Each additional clip of the same shot_type loses 0.18 score after the
    first occurrence — forcing visual variety at selection time.

    vis_sigs/text_empty: silent clips embed identically (their transcripts
    are all empty), so text redundancy is blind to them. When either clip of
    a pair has no transcript, redundancy is measured on the colour-histogram
    visual signature instead — same-scene b-roll finally reads as redundant.

    costs/budget_sec, when provided, turn selection into a greedy knapsack:
    clips are added in MMR order until their summed planned screen time
    reaches budget_sec (the clip that crosses the budget is still included,
    so the pool slightly over-fills — the render allocator trims down, never
    pads up). k remains an absolute upper bound on count.
    """
    if not indices:
        return []

    def _pair_redundancy(i: int, j: int) -> float:
        if (
            text_empty is not None
            and vis_sigs is not None
            and (text_empty[i] or text_empty[j])
        ):
            si, sj = vis_sigs[i], vis_sigs[j]
            if si is not None and sj is not None:
                return _cosine_sim(
                    np.asarray(si, dtype=np.float32), np.asarray(sj, dtype=np.float32)
                )
        return _cosine_sim(embeds[i], embeds[j])

    chosen = [max(indices, key=lambda i: rel_scores[i])]
    selected_shots: List[Optional[str]] = [
        shot_types[chosen[0]] if shot_types else None
    ]
    spent = float(costs[chosen[0]]) if costs is not None else 0.0
    remaining = set(indices) - set(chosen)
    while remaining and len(chosen) < k:
        if (
            budget_sec is not None
            and costs is not None
            and spent >= budget_sec
            and len(chosen) >= min_count
        ):
            break
        best_i = None
        best_score = -1e9
        for i in remaining:
            redundancy = max(_pair_redundancy(i, j) for j in chosen) if chosen else 0.0
            score = lam * float(rel_scores[i]) - (1.0 - lam) * float(redundancy)
            # Shot-type diversity penalty per duplicate beyond first occurrence.
            # Prevents selecting 3 wide shots when a close-up exists (even if
            # slightly less relevant) — how a human editor enforces variety.
            if shot_types:
                cand_shot = shot_types[i]
                already = sum(1 for s in selected_shots if s == cand_shot)
                score -= 0.18 * max(0, already - 1)
            if score > best_score:
                best_score = score
                best_i = i
        chosen.append(best_i)
        selected_shots.append(shot_types[best_i] if shot_types else None)
        if costs is not None:
            spent += float(costs[best_i])
        remaining.remove(best_i)
    return chosen

# Desired emotional arc per tone — used in the editorial rerank prompt so GPT-4o
# reasons about sequence shape, not just semantic similarity.
_ARC_DESCRIPTIONS: Dict[str, str] = {
    "energetic":   "start high-energy → build excitement → dramatic peak → strong close",
    "epic":        "powerful open → tension builds → dramatic crescendo → triumphant close",
    "cinematic":   "intriguing open → develop story beats → emotional turn → inspiring payoff",
    "sentimental": "gentle open → personal moments → emotional depth → uplifting resolution",
    "calm":        "peaceful establish → gentle journey → quiet reflection → serene close",
}

_TRANSITION_GUIDE: Dict[str, str] = {
    "cut":         "hard cut — THE DEFAULT. Use for most cuts, especially on the beat or between related shots",
    "crossfade":   "dissolve — time passing, memory, gentle emotional resolution. Use sparingly",
    "fadein":      "rises from black — a new chapter or soft emotional reset. Rare",
    "fadeout":     "settles to black — a pause before a new beat. Rare",
    "zoom_in":     "punch-in energy — only for energetic/epic edits, at most once or twice",
    "zoom_out":    "pull-back release after a climax — rare",
    "slide_left":  "kinetic slide — energetic edits only, very sparingly",
    "slide_right": "kinetic slide — energetic edits only, very sparingly",
    "slide_up":    "kinetic slide — energetic edits only, very sparingly",
    "slide_down":  "kinetic slide — energetic edits only, very sparingly",
}

_SEQ_KEY_RE = re.compile(r"^\s*(\d+)\s*(?:[.:m]\s*(\d+))?\s*$")


def _parse_seq_key(item) -> Optional[Tuple[int, Optional[int]]]:
    """'3' / 3 → (3, None); '3.1' / '3:1' / '3m1' → (3, 1)."""
    if isinstance(item, bool):
        return None
    if isinstance(item, int):
        return (item, None)
    if isinstance(item, float) and item.is_integer():
        return (int(item), None)
    m = _SEQ_KEY_RE.match(str(item))
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)) if m.group(2) is not None else None)


def _llm_arc_pass(
    story: str,
    transcriptions: List[Dict[str, str]],
    candidate_indices: List[int],
    api_key: Optional[str],
    tone: Optional[str] = None,
    visual_meta: Optional[Dict[str, Dict]] = None,
    costs: Optional[List[float]] = None,
    budget_sec: Optional[float] = None,
    rel_scores: Optional[np.ndarray] = None,
    avg_shot_len: Optional[float] = None,
    music_profile: Optional[Dict] = None,
    extras_out: Optional[Dict] = None,
) -> Optional[Tuple[List[int], Dict[int, float], Dict[int, str]]]:
    """Single structured editorial pass.

    The model sees every candidate clip (with its distinct moments, planned
    screen time, the duration budget and — when there is music — where the
    soundtrack's drops fall), and returns:
      order        sequence of clip ids, or "id.m" to use moment m of a clip
                   as its own shot (moments of one clip may be placed apart)
      dropped      clip ids removed
      weights      relative screen time per kept clip / moment
      transitions  effect for the cut INTO each item ("cut" by default)
      slots        hook | build | climax | resolution per item

    Returns (ordered clip ids, {clip_id: weight}, {clip_id: transition}) for
    backwards compatibility; the moment-level sequence, per-item slots,
    weights and transitions go into extras_out when provided. None on
    failure (callers fall back to deterministic ordering).
    """
    if not api_key or not candidate_indices:
        return None

    try:
        from llm import chat_json
        from transition import list_available_transitions

        tone_label = (tone or "cinematic").strip().lower()
        arc_desc = _ARC_DESCRIPTIONS.get(tone_label, "hook → development → emotional peak → payoff")
        transition_vocab = list_available_transitions()
        guide = {k: v for k, v in _TRANSITION_GUIDE.items() if k in transition_vocab}

        _min_keep_floor = min(
            len(candidate_indices),
            max(4, math.ceil(budget_sec / avg_shot_len)) if (budget_sec and avg_shot_len) else 4,
        )

        clip_lines = []
        moment_counts: Dict[int, int] = {}
        for idx in candidate_indices:
            t = transcriptions[idx]
            path = t.get("path", "")
            vm = (visual_meta or {}).get(path, {})
            text = re.sub(r"\s+", " ", str(t.get("text", "") or "").strip())
            line = {
                "id": idx,
                "role": vm.get("narrative_role") or "development",
                "shot": vm.get("shot_type") or "unknown",
                "emotion": vm.get("emotion") or "neutral",
                "quality": round(float(vm.get("visual_quality") or vm.get("visual_score") or 0.5), 2),
                "relevance": round(float(vm.get("story_relevance") or 0.5), 2),
                "motion": round(float(vm.get("motion") or 0.0), 2),
                "seconds": round(float(costs[idx]), 1) if costs is not None else None,
                "peak_sec": vm.get("emotional_peak_sec"),
                "desc": (vm.get("description") or "")[:300],
                "tags": (vm.get("tags") or [])[:8],
                "speech": text[:300],
            }
            moments = vm.get("moments") or vm.get("segments") or []
            if len(moments) >= 2:
                moment_counts[idx] = len(moments)
                line["moments"] = [
                    {"m": mi, "start": m.get("start_sec"), "end": m.get("end_sec"),
                     "shot": m.get("shot_type"), "emotion": m.get("emotion"),
                     "score": round(float(m.get("visual_score") or 0.5), 2),
                     "desc": (m.get("description") or "")[:140]}
                    for mi, m in enumerate(moments)
                ]
            clip_lines.append(line)

        rules = [
            "OPEN with the strongest hook: action, striking visual, or emotional grab — never static/generic.",
            "Assign every kept item an arc slot: hook | build | climax | resolution.",
            "CLOSE with resolution/payoff — emotional close-up or wide establishing shot.",
            "Never place the same shot type back-to-back when another order exists.",
            "Avoid jarring cuts: no close_up ↔ extreme_wide jumps; move emotion gradually.",
            "Clips with 'moments' contain several distinct shots. To use a moment as its own shot, put "
            "\"<id>.<m>\" in order (e.g. \"7.1\"). Use only the best moments; moments of the same clip "
            "should usually NOT sit next to each other. A plain id uses the clip's single best window.",
            f"Each clip's 'seconds' is its planned screen time. If the kept items' summed seconds exceed "
            f"duration_budget_sec, DROP the weakest (low quality/relevance, redundant scenes) — but keep "
            f"at least {_min_keep_floor} clips so no single clip has to run far past its planned seconds.",
            "For every KEPT item, assign a screen_time_weight (0.4-2.0): how much more or less time it "
            "deserves relative to an average item in THIS edit. Climax/payoff usually 1.4-2.0; "
            "connective b-roll 0.4-0.7.",
            "For every kept item EXCEPT the first, pick the transition INTO it from transition_vocab. "
            "Professional short-form is mostly hard cuts: use \"cut\" for at least 70% of transitions; "
            "dissolves only for time passing or emotional resolution; kinetic effects only in energetic/"
            "epic edits and at most once or twice.",
        ]
        if music_profile and (music_profile.get("drops_sec") or music_profile.get("peak_energy_sec") is not None):
            rules.append(
                "MUSIC: 'music.drops_sec' are edit-timeline seconds where the soundtrack's energy jumps "
                "(peak_energy_sec is its loudest point). Place the CLIMAX item so it STARTS on the first "
                "major drop (or the peak if there are no drops): the summed 'seconds' of the items before "
                "it should be close to that time. Match calmer items to low-energy stretches "
                "(music.energy_by_10pct gives energy per tenth of the edit)."
            )
        else:
            rules.append("Place the climax (highest emotion/motion) about 60-75% of the way through.")

        payload = {
            "task": ("You are the lead editor assembling a short-form video. "
                     "Arrange these clips into a story arc; drop weak clips if needed."),
            "tone": tone_label,
            "story": (story or "")[:1200],
            "arc": arc_desc,
            "duration_budget_sec": round(float(budget_sec), 1) if budget_sec else None,
            "music": music_profile or None,
            "clips": clip_lines,
            "rules": rules,
            "transition_vocab": guide,
            "format": {
                "order": ["clip ids or \"id.m\" moment refs in final sequence"],
                "dropped": ["removed clip ids"],
                "weights": {"id or id.m (string)": "screen_time_weight float"},
                "transitions": {"id or id.m (string), omit the first item": "transition name"},
                "slots": {"id or id.m (string)": "hook|build|climax|resolution"},
            },
        }
        n_items = len(candidate_indices) + sum(moment_counts.values())
        max_tokens = min(8000, 500 + 70 * n_items)
        _budget_label = f"{payload['duration_budget_sec']}s" if payload["duration_budget_sec"] else "none"
        print(f"[ARC] Structured arc pass on {len(candidate_indices)} clips "
              f"({sum(moment_counts.values())} moments, tone={tone_label}, budget={_budget_label}, "
              f"music={'yes' if music_profile else 'no'})")

        parsed = chat_json(
            [{"role": "system", "content": "You are a professional video editor. Output strict JSON only."},
             {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            api_key=api_key, purpose="arc", max_tokens=max_tokens,
        )
        raw_order = parsed.get("order", []) or []
        raw_dropped = parsed.get("dropped", []) or []
        raw_weights = parsed.get("weights", {}) or {}
        raw_transitions = parsed.get("transitions", {}) or {}
        raw_slots = parsed.get("slots", {}) or {}

        allowed = set(candidate_indices)

        def _valid_key(k) -> Optional[Tuple[int, Optional[int]]]:
            pk = _parse_seq_key(k)
            if not pk or pk[0] not in allowed:
                return None
            if pk[1] is not None and not (0 <= pk[1] < moment_counts.get(pk[0], 0)):
                return None
            return pk

        weights: Dict[int, float] = {}
        item_weights: Dict[Tuple[int, Optional[int]], float] = {}
        if isinstance(raw_weights, dict):
            for k, v in raw_weights.items():
                pk = _valid_key(k)
                try:
                    w = float(v)
                except (TypeError, ValueError):
                    continue
                if pk is None or w <= 0:
                    continue
                w = max(0.2, min(2.5, w))
                item_weights[pk] = w
                if pk[1] is None:
                    weights[pk[0]] = w
        transitions: Dict[int, str] = {}
        item_transitions: Dict[Tuple[int, Optional[int]], str] = {}
        if isinstance(raw_transitions, dict):
            for k, v in raw_transitions.items():
                pk = _valid_key(k)
                ttype = str(v or "").strip().lower()
                if pk is None or ttype not in transition_vocab:
                    continue
                item_transitions[pk] = ttype
                if pk[1] is None:
                    transitions[pk[0]] = ttype
        item_slots: Dict[Tuple[int, Optional[int]], str] = {}
        if isinstance(raw_slots, dict):
            for k, v in raw_slots.items():
                pk = _valid_key(k)
                slot = str(v or "").strip().lower()
                if pk is not None and slot in ("hook", "build", "climax", "resolution"):
                    item_slots[pk] = slot

        dropped: set = set()
        for item in raw_dropped:
            pk = _parse_seq_key(item)
            if pk and pk[0] in allowed:
                dropped.add(pk[0])

        sequence: List[Tuple[int, Optional[int]]] = []
        for item in raw_order:
            pk = _valid_key(item)
            if pk is None or pk[0] in dropped or pk in sequence:
                continue
            sequence.append(pk)
        with_moments = {c for c, m in sequence if m is not None}
        sequence = [(c, m) for c, m in sequence if m is not None or c not in with_moments]

        seen: set = set()
        cleaned: List[int] = []
        for c, _m in sequence:
            if c not in seen:
                seen.add(c)
                cleaned.append(c)

        for idx in candidate_indices:  # neither kept nor dropped → keep
            if idx not in seen and idx not in dropped:
                cleaned.append(idx)
                seen.add(idx)

        min_keep = _min_keep_floor
        if len(cleaned) < min_keep:
            for idx in candidate_indices:
                if idx not in seen:
                    cleaned.append(idx)
                    seen.add(idx)
                if len(cleaned) >= min_keep:
                    break

        if costs is not None and budget_sec:
            def _rel(i: int) -> float:
                return float(rel_scores[i]) if rel_scores is not None else 0.0
            total = sum(float(costs[i]) for i in cleaned)
            while total > budget_sec * 1.05 and len(cleaned) > min_keep and len(cleaned) > 2:
                victim = min(cleaned[1:-1], key=_rel, default=None)
                if victim is None:
                    break
                cleaned.remove(victim)
                total -= float(costs[victim])
                dropped.add(victim)

        if dropped:
            print(f"[ARC] Dropped {len(dropped)} clip(s) to fit budget/arc: {sorted(dropped)}")

        kept = set(cleaned)
        sequence = [(c, m) for c, m in sequence if c in kept]
        in_seq = {c for c, _ in sequence}
        sequence += [(c, None) for c in cleaned if c not in in_seq]
        # Keep the clip-level order consistent with the moment-level sequence.
        order_from_seq: List[int] = []
        for c, _ in sequence:
            if c not in order_from_seq:
                order_from_seq.append(c)
        cleaned = order_from_seq

        if extras_out is not None:
            extras_out["sequence"] = sequence
            extras_out["item_weights"] = item_weights
            extras_out["item_transitions"] = item_transitions
            extras_out["item_slots"] = item_slots

        return (cleaned, weights, transitions) if cleaned else None
    except Exception as _e:
        print(f"⚠️ [ARC] Structured arc pass failed: {repr(_e)}")
        return None


def _fallback_title(story: str) -> str:
    first = re.split(r"[\n.!?]", (story or "").strip())[0]
    words = first.split()[:5]
    return " ".join(words).upper() if words else "KEEMOGRAPHY PRESENTS"


def _llm_story_plan(story: str, api_key: Optional[str], tone: Optional[str] = None,
                    out: Optional[Dict] = None) -> Optional[List[str]]:
    """3-6 narrative beats for the story, plus (into out["title"]) a short
    title for the opening card."""
    if out is not None:
        out.setdefault("title", _fallback_title(story))
    if not api_key:
        return None
    try:
        from llm import chat_json
        payload = {
            "task": "Create a concise edit blueprint and a title card.",
            "instructions": [
                "Return strict JSON only.",
                "Provide 3 to 6 beats in narrative order, each a short phrase (max 10 words).",
                "title: 2-5 evocative words for an opening title card — no quotes, no emoji.",
            ],
            "tone": (tone or "cinematic"),
            "story": story,
            "format": {"beats": ["hook", "development", "turn", "payoff"], "title": "string"},
        }
        parsed = chat_json(
            [{"role": "system", "content": "You are a senior narrative video editor. Output strict JSON only."},
             {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            api_key=api_key, purpose="plan", max_tokens=300, temperature=0.1,
        )
        title = str(parsed.get("title") or "").strip().strip('"')
        if out is not None and title:
            out["title"] = title[:48]
        beats = parsed.get("beats", [])
        clean = [str(b).strip() for b in beats if str(b).strip()]
        return clean[:8] if clean else None
    except Exception:
        return None



def _pin_hook_and_payoff(result: List[Dict]) -> List[Dict]:
    """Ensure the edit opens with the best hook and closes with the best payoff.

    A human editor agonizes over the opening and closing shots. This function
    enforces that invariant after all other ordering passes are complete.
    - Opening: highest hook_score (narrative_role==hook OR exciting/dramatic/inspiring emotion
      AND wide/action shot_type)
    - Closing: highest payoff_score (narrative_role==payoff OR inspiring/happy/dramatic emotion)
    Only swaps if a better candidate exists elsewhere in the list.
    """
    if len(result) < 3:
        return result

    _hook_emotions = {"exciting", "dramatic", "inspiring"}
    _hook_shots    = {"wide", "action", "extreme_wide", "landscape"}
    _payoff_emotions = {"inspiring", "happy", "dramatic", "calm"}
    _payoff_shots    = {"wide", "extreme_wide", "close_up", "landscape"}

    def _hook_score(clip: Dict) -> float:
        s = 0.0
        if clip.get("narrative_role") == "hook":              s += 2.0
        if clip.get("emotion") in _hook_emotions:             s += 1.0
        if clip.get("shot_type") in _hook_shots:              s += 0.5
        s += float(clip.get("visual_score") or 0.5)
        return s

    def _payoff_score(clip: Dict) -> float:
        s = 0.0
        if clip.get("narrative_role") == "payoff":            s += 2.0
        if clip.get("emotion") in _payoff_emotions:           s += 1.0
        if clip.get("shot_type") in _payoff_shots:            s += 0.5
        s += float(clip.get("visual_score") or 0.5)
        return s

    # Pin opening: find best hook anywhere except the last position
    best_hook_idx = max(range(len(result) - 1), key=lambda i: _hook_score(result[i]))
    if best_hook_idx != 0:
        result[0], result[best_hook_idx] = result[best_hook_idx], result[0]

    # Pin closing: find best payoff anywhere except the first position (now pinned)
    best_payoff_idx = max(range(1, len(result)), key=lambda i: _payoff_score(result[i]))
    if best_payoff_idx != len(result) - 1:
        result[-1], result[best_payoff_idx] = result[best_payoff_idx], result[-1]

    print(f"[EDITORIAL] Pinned opening: {result[0].get('emotion','?')} {result[0].get('shot_type','?')} "
          f"({result[0].get('narrative_role','?')})  |  "
          f"closing: {result[-1].get('emotion','?')} {result[-1].get('shot_type','?')} "
          f"({result[-1].get('narrative_role','?')})")
    return result


def _reduce_adjacent_similarity(
    result: List[Dict],
    sim_threshold: float = 0.92,
    max_swaps: int = 3,
) -> List[Dict]:
    """Break up back-to-back near-identical scenes.

    Transcript embeddings can't see that two clips show the same location and
    lighting; the colour-histogram vis_sig can. Any adjacent pair whose
    signatures match above sim_threshold gets the second clip swapped with a
    later clip, provided the swap doesn't create a new same-scene pair.
    Opener and closer stay pinned."""
    if len(result) < 4:
        return result

    def _vis_sim(a: Dict, b: Dict) -> float:
        sa, sb = a.get("vis_sig"), b.get("vis_sig")
        if not sa or not sb:
            return 0.0
        return _cosine_sim(np.asarray(sa, dtype=np.float32),
                           np.asarray(sb, dtype=np.float32))

    def _pair_bad(k: int) -> bool:
        return 0 <= k < len(result) - 1 and _vis_sim(result[k], result[k + 1]) >= sim_threshold

    swaps = 0
    i = 0
    while i < len(result) - 2 and swaps < max_swaps:  # i+1 never touches the closer
        if not _pair_bad(i):
            i += 1
            continue
        for j in range(i + 2, len(result) - 1):  # j never touches the closer either
            result[i + 1], result[j] = result[j], result[i + 1]
            if not (_pair_bad(i) or _pair_bad(i + 1) or _pair_bad(j - 1) or _pair_bad(j)):
                swaps += 1
                print(f"[VARIETY] Swapped positions {i + 1}<->{j} to break a same-scene run")
                break
            result[i + 1], result[j] = result[j], result[i + 1]  # revert
        i += 1
    return result


_SHOT_BANDS = {
    "energetic":   (1.8, 2.6, 4.5),
    "epic":        (2.2, 3.2, 5.5),
    "cinematic":   (2.5, 3.8, 6.5),
    "sentimental": (3.0, 4.2, 7.5),
    "calm":        (3.5, 4.8, 9.0),
}


def shot_band(tone: Optional[str]) -> Tuple[float, float, float]:
    """Per-tone (min, average, max) planned shot length in seconds."""
    return _SHOT_BANDS.get((tone or "").strip().lower(), _SHOT_BANDS["cinematic"])


def _top_moments(moments: List[Dict], k: int = 2) -> List[Dict]:
    """Best k moments by visual score, returned in timeline order."""
    best = sorted(moments or [], key=lambda m: float(m.get("visual_score") or 0.0), reverse=True)[:k]
    return sorted(best, key=lambda m: float(m.get("start_sec") or 0.0))


def planned_cost(d: Dict, tone: Optional[str]) -> float:
    """Planned screen time (sec) an entry/clip dict contributes to the edit."""
    mn, avg, mx = shot_band(tone)
    segs = d.get("segments") or []
    if len(segs) >= 2:
        return sum(max(mn, min(mx, float(s.get("end_sec", 0.0)) - float(s.get("start_sec", 0.0))))
                   for s in _top_moments(segs))
    ts, te = d.get("trim_start_sec"), d.get("trim_end_sec")
    if ts is not None and te is not None and float(te) > float(ts):
        usable = float(te) - float(ts)
    else:
        usable = float(d.get("duration_sec") or 0.0)
    if usable <= 0.0:
        usable = avg
    return max(mn, min(mx, usable))


def score_clips_with_story(
    transcriptions: List[Dict[str, str]],
    story: str,
    priority_keywords: Optional[List[str]] = None,
    exclude_keywords: Optional[List[str]] = None,
    tone: Optional[str] = None,
    target_duration_sec: Optional[int] = None,
    openai_api_key: Optional[str] = None,
    progress_callback: Optional[callable] = None,  # (done, total, clip_name)
    vision_mode: str = "auto",  # "auto" | "gemini" | "gpt4o" — forced by A/B compare
    music_profile: Optional[Dict] = None,      # music.music_structure(...) of the soundtrack
    analysis_out: Optional[Dict] = None,       # filled with pool/title/beats for the storyboard
    transcribe_with_gemini: bool = False,      # take transcripts from the Gemini analysis
) -> List[Dict]:
    """
    Rank, select and sequence clips for the story.

    Returns the edit as an ordered list of timeline ENTRIES. An entry is a
    clip (its best window) or one moment of a clip; the same path can appear
    more than once when the arc pass uses several moments of one clip. Each
    entry carries path, trim window, narrative/shot/emotion metadata, the arc
    pass's weight/transition/slot, speech timestamps (for speech-safe cuts and
    J/L-cuts), the face centre (for reframing) and the feature vector used for
    feedback learning.
    """
    import feedback

    out = analysis_out if analysis_out is not None else {}
    api_key = _get_api_key(openai_api_key)
    out["title"] = _fallback_title(story)
    if not api_key:
        print("⚠️ [SCORE] No API key — skipping all AI analysis, using defaults for all clips")
        res = [{"path": t["path"], "narrative_role": "development",
                "shot_type": "unknown", "emotion": "neutral", "visual_score": 0.5,
                "speech": {"segments": t.get("segments") or [], "words": t.get("words") or []}}
               for t in transcriptions if t.get("path")]
        out["pool"] = [dict(r, clip_index=i) for i, r in enumerate(res)]
        return res

    story_text = str(story or "").strip() or " "

    # ── Step 1: story beats + title card ─────────────────────────────────
    _plan_out: Dict = {}
    _llm_plan = _llm_story_plan(story_text, api_key, tone, out=_plan_out)
    if not _llm_plan:
        print("⚠️ [SCORE] LLM story plan failed — using punctuation split as fallback")
    story_segments = _llm_plan or _split_story_into_segments(story_text)
    out["title"] = _plan_out.get("title") or out["title"]
    out["beats"] = story_segments

    # ── Step 2: story-agnostic vision + sensory analysis (cached) ────────
    visual_meta: Dict[str, Dict]
    visual_meta, _failed_clips = _score_clips_visually(
        transcriptions, api_key,
        progress_callback=progress_callback,
        vision_mode=vision_mode,
        with_speech=transcribe_with_gemini,
    )
    if _failed_clips > 0:
        print(f"⚠️ [SCORE] {_failed_clips}/{len(transcriptions)} clip(s) fell back to default metadata")

    if transcribe_with_gemini:
        for t in transcriptions:
            vm = visual_meta.get(t.get("path", ""), {})
            segs = vm.get("speech_segments") or []
            if segs and not (t.get("text") or "").strip():
                t["text"] = " ".join(s["text"] for s in segs if s.get("text"))
                t["segments"] = segs
                t["words"] = []

    texts = [str(t.get("text", "") or "") for t in transcriptions]
    n = len(transcriptions)

    def _vm(i: int) -> Dict:
        return visual_meta.get(transcriptions[i].get("path", ""), {})

    # ── Step 3: story fit — every clip judged against the others ─────────
    fit_clips = []
    for i in range(n):
        vm = _vm(i)
        fit_clips.append({
            "id": i,
            "description": (vm.get("description") or "")[:300],
            "tags": (vm.get("tags") or [])[:8],
            "shot": vm.get("shot_type") or "unknown",
            "emotion": vm.get("emotion") or "neutral",
            "speech": re.sub(r"\s+", " ", texts[i]).strip()[:300],
            "seconds": round(float(vm.get("duration_sec") or 0.0), 1),
            "moments": [(m.get("description") or "")[:100] for m in (vm.get("moments") or [])],
        })
    fit = _story_fit_pass(story_text, story_segments, tone or "", fit_clips, api_key)
    if not fit:
        print("⚠️ [SCORE] Story-fit pass unavailable — relevance falls back to embeddings")
    for i in range(n):
        vm = _vm(i)
        if not vm:
            continue
        f = fit.get(i)
        vm["story_relevance"] = float(f["relevance"]) if f else 0.5
        vm["narrative_role"] = f["role"] if f else (vm.get("narrative_role") or "development")
        vq = float(vm.get("visual_quality") or 0.5)
        vm["visual_score"] = round(0.40 * vq + 0.60 * vm["story_relevance"], 4)

    # Spread visual_score across the batch so the allocator can tell clips apart.
    _vs_values = [float(_vm(i).get("visual_score", 0.5)) for i in range(n)] or [0.5]
    _vs_min, _vs_max = min(_vs_values), max(_vs_values)
    if _vs_max - _vs_min > 0.05:
        for i in range(n):
            vm = _vm(i)
            if vm:
                raw_vs = float(vm.get("visual_score", 0.5))
                vm["visual_score"] = round(0.15 + 0.80 * (raw_vs - _vs_min) / (_vs_max - _vs_min), 4)

    story_keywords = _auto_keywords(story_text)
    pri = set(priority_keywords or [])
    exc = set(exclude_keywords or [])

    # Text used for matching = speech + what the camera sees, so silent b-roll
    # can still match the story semantically and lexically.
    match_texts = [
        " ".join([texts[i], _vm(i).get("description") or "", " ".join(_vm(i).get("tags") or [])]).strip()
        for i in range(n)
    ]
    qualities = np.array([_text_quality(text) for text in texts], dtype=np.float32)
    valid_idx = [
        i for i, q in enumerate(qualities)
        if q >= 0.12 or _vm(i).get("visual_score", 0.0) >= 0.40
    ] or list(range(n))

    clip_vecs = _safe_embed_texts(match_texts, api_key)
    segment_vecs = _safe_embed_texts(story_segments, api_key)

    _min_shot, avg_shot_len, _max_shot = shot_band(tone)
    desired_duration = float(target_duration_sec) if target_duration_sec else 45.0
    # Plan ~15% more screen time than the target: transitions overlap and the
    # allocator trims down, never pads up.
    planning_budget = desired_duration * 1.15
    _costs = [planned_cost(_vm(i) or {}, tone) for i in range(n)]

    def _norm_signal(key: str) -> List[float]:
        vals = [_vm(i).get(key) for i in range(n)]
        known = [float(v) for v in vals if v is not None]
        if len(known) < 2 or (max(known) - min(known)) < 1e-6:
            return [0.5] * len(vals)
        lo, hi = min(known), max(known)
        return [((float(v) - lo) / (hi - lo)) if v is not None else 0.5 for v in vals]

    _motion_n = _norm_signal("motion")
    _audio_n = _norm_signal("audio_energy")

    if clip_vecs is not None and segment_vecs is not None:
        seg_sims = np.zeros((n, len(story_segments)), dtype=np.float32)
        for i in range(n):
            for j in range(len(story_segments)):
                seg_sims[i, j] = _cosine_sim(clip_vecs[i], segment_vecs[j])
    else:
        print("⚠️ [SCORE] Embeddings unavailable — no semantic story matching")
        seg_sims = np.zeros((n, max(1, len(story_segments))), dtype=np.float32)
    semantic_max = seg_sims.max(axis=1)
    semantic_mean = seg_sims.mean(axis=1)
    best_segment = seg_sims.argmax(axis=1)

    features: List[Dict] = []
    rel_scores = np.zeros(n, dtype=np.float32)
    for i, t in enumerate(transcriptions):
        vm_i = _vm(i)
        speech_lower = texts[i].lower()
        match_lower = match_texts[i].lower()
        has_transcript = len(speech_lower.strip()) > 20
        lexical = _lexical_overlap(match_lower, story_keywords)
        pri_bonus = sum(1.0 for k in pri if k.lower() in match_lower) * 0.08
        exc_penalty = sum(1.0 for k in exc if k.lower() in match_lower) * 0.12
        vq = float(vm_i.get("visual_quality") or 0.5)
        sr = float(vm_i.get("story_relevance") or 0.5)
        face = float(vm_i.get("face_ratio") or 0.0)
        features.append({
            "semantic_max": round(float(semantic_max[i]), 4),
            "semantic_mean": round(float(semantic_mean[i]), 4),
            "lexical": round(float(lexical), 4),
            "story_relevance": round(sr, 4),
            "visual_quality": round(vq, 4),
            "motion": round(float(_motion_n[i]), 4),
            "audio": round(float(_audio_n[i]), 4),
            "face": round(face, 4),
            "text_quality": round(float(qualities[i]), 4),
            "has_transcript": 1.0 if has_transcript else 0.0,
        })
        if has_transcript:
            rel_scores[i] = (
                0.30 * float(semantic_max[i])
                + 0.08 * float(semantic_mean[i])
                + 0.10 * float(lexical)
                + 0.16 * sr
                + 0.14 * vq
                + 0.09 * float(_motion_n[i])
                + 0.05 * float(_audio_n[i])
                + 0.08 * face
                + pri_bonus - exc_penalty
                - (1.0 - float(qualities[i])) * 0.15
            )
        else:
            rel_scores[i] = (
                0.24 * vq
                + 0.18 * sr
                + 0.12 * float(semantic_max[i])
                + 0.08 * float(lexical)
                + 0.16 * float(_motion_n[i])
                + 0.08 * float(_audio_n[i])
                + 0.10 * face
                + 0.04 * float(qualities[i])
                + pri_bonus - exc_penalty
            )

    _bonus = feedback.learned_bonus(features)
    if _bonus is not None:
        rel_scores = rel_scores + _bonus
        print(f"[FEEDBACK] Applied learned preference bonus (±{float(np.abs(_bonus).max()):.2f})")

    candidate_indices = sorted(valid_idx, key=lambda i: float(rel_scores[i]), reverse=True) or list(range(n))
    top_pool = list(candidate_indices)

    if clip_vecs is not None:
        chosen = _mmr_select(
            top_pool, rel_scores, clip_vecs,
            k=len(top_pool),
            shot_types=[_vm(i).get("shot_type") or "unknown" for i in range(n)],
            costs=_costs,
            budget_sec=planning_budget,
            min_count=min(4, len(top_pool)),
            vis_sigs=[_vm(i).get("vis_sig") for i in range(n)],
            text_empty=[len(texts[i].strip()) <= 20 for i in range(n)],
        )
    else:
        chosen = list(top_pool)

    beat_cover: List[int] = []
    used: set = set()
    if clip_vecs is not None and segment_vecs is not None:
        for beat_idx in range(len(story_segments)):
            ranked_for_beat = sorted(
                top_pool,
                key=lambda i: (float(seg_sims[i, beat_idx]) + 0.25 * float(rel_scores[i])),
                reverse=True,
            )
            for idx in ranked_for_beat:
                if idx not in used and (qualities[idx] >= 0.15 or _vm(idx).get("visual_score", 0) >= 0.5):
                    beat_cover.append(idx)
                    used.add(idx)
                    break

    ordered_full = beat_cover + [idx for idx in chosen if idx not in used]
    ordered: List[int] = []
    _spent = 0.0
    _min_n = min(4, len(ordered_full))
    for idx in ordered_full:
        if _spent >= planning_budget and len(ordered) >= _min_n:
            break
        ordered.append(idx)
        _spent += _costs[idx]
    if not ordered:
        ordered = sorted(chosen, key=lambda i: (int(best_segment[i]), -float(rel_scores[i])))

    # ── Step 4: structured editorial arc pass ────────────────────────────
    _extras: Dict = {}
    _arc_result = _llm_arc_pass(
        story=story_text,
        transcriptions=transcriptions,
        candidate_indices=ordered,
        api_key=api_key,
        tone=tone,
        visual_meta=visual_meta,
        costs=_costs,
        budget_sec=planning_budget,
        rel_scores=rel_scores,
        avg_shot_len=avg_shot_len,
        music_profile=music_profile,
        extras_out=_extras,
    )
    _arc_applied = bool(_arc_result)
    _arc_weights: Dict[int, float] = {}
    _arc_transitions: Dict[int, str] = {}
    if _arc_result:
        ordered, _arc_weights, _arc_transitions = _arc_result
    sequence: List[Tuple[int, Optional[int]]] = (
        _extras.get("sequence") or [(i, None) for i in ordered]
    ) if _arc_applied else [(i, None) for i in ordered]
    item_weights = _extras.get("item_weights") or {}
    item_transitions = _extras.get("item_transitions") or {}
    item_slots = _extras.get("item_slots") or {}

    def _entry_for(i: int, m: Optional[int] = None) -> Dict:
        t = transcriptions[i]
        path = t.get("path", "")
        vm = visual_meta.get(path, {})
        moments = vm.get("moments") or vm.get("segments") or []
        e = {
            "path":            path,
            "clip_index":      i,
            "narrative_role":  vm.get("narrative_role") or "development",
            "shot_type":       vm.get("shot_type", "unknown"),
            "emotion":         vm.get("emotion", "neutral"),
            "visual_score":    vm.get("visual_score", 0.5),
            "visual_quality":  vm.get("visual_quality"),
            "story_relevance": vm.get("story_relevance"),
            "relevance_score": round(float(rel_scores[i]), 4),
            "arc_weight":      item_weights.get((i, m), _arc_weights.get(i) if m is None else None),
            "arc_transition":  item_transitions.get((i, m), _arc_transitions.get(i) if m is None else None),
            "arc_slot":        item_slots.get((i, m)),
            "description":     vm.get("description", ""),
            "tags":            vm.get("tags") or [],
            "duration_sec":    vm.get("duration_sec"),
            "vis_sig":         vm.get("vis_sig"),
            "face_center":     vm.get("face_center"),
            "best_moment_sec": vm.get("best_moment_sec"),
            "emotional_peak_sec": vm.get("emotional_peak_sec"),
            "trim_start_sec":  vm.get("trim_start_sec"),
            "trim_end_sec":    vm.get("trim_end_sec"),
            "moments":         moments,
            "moment_index":    None,
            "speech":          {"segments": t.get("segments") or [], "words": t.get("words") or []},
            "transcript":      texts[i][:500],
            "features":        features[i],
        }
        if m is not None and 0 <= m < len(moments):
            mo = moments[m]
            s, en = float(mo["start_sec"]), float(mo["end_sec"])
            ep = vm.get("emotional_peak_sec")
            e.update({
                "trim_start_sec": s, "trim_end_sec": en,
                "best_moment_sec": mo.get("best_moment_sec", (s + en) / 2),
                "emotional_peak_sec": ep if (ep is not None and s <= float(ep) <= en) else None,
                "shot_type": mo.get("shot_type") or e["shot_type"],
                "emotion": mo.get("emotion") or e["emotion"],
                "description": mo.get("description") or e["description"],
                "visual_score": float(mo.get("visual_score") or e["visual_score"] or 0.5),
                "moment_index": m,
                "segments": [],
            })
        elif _arc_applied:
            e["segments"] = []  # plain id → the clip's single best window
        else:
            top = _top_moments(moments) if len(moments) >= 2 else []
            e["segments"] = top if len(top) >= 2 else []
        return e

    result: List[Dict] = [_entry_for(i, m) for i, m in sequence if transcriptions[i].get("path")]
    full_pool = [_entry_for(i) for i in range(n) if transcriptions[i].get("path")]
    out["pool"] = full_pool
    out["visual_meta"] = visual_meta
    out["arc_applied"] = _arc_applied

    if result:
        result = _fix_shot_continuity(
            result, full_pool, max_fixes=4,
            cost_of=lambda d: planned_cost(d, tone), budget_sec=planning_budget,
            protect_ends=_arc_applied,
        )
        if not _arc_applied:
            result = _pin_hook_and_payoff(result)
        result = _reduce_adjacent_similarity(result)
        return result
    return [
        {"path": t["path"], "narrative_role": "development",
         "shot_type": "unknown", "emotion": "neutral", "visual_score": 0.5, "description": ""}
        for t in transcriptions if t.get("path")
    ]

