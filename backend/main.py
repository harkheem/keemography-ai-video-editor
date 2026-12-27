# backend/main.py
# FastAPI backend for Keemography AI Video Editor
# Run with: cd "ai_video_editor_mvp" && ./start.sh

# (from the project root, with project root in PYTHONPATH)

import asyncio
import gc
import ipaddress
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles


# ── Add project root to path so editor / scoring / app_utils are importable ──
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from app_utils import (  # noqa: F401
    filter_existing,
    normalize_drive_dropbox,
    normalize_to_paths,
    probe_duration_seconds,
    transcribe_videos_with_split,
)
from editor import generate_video
from scoring import score_clips_with_story
import local_ai
import push
from planner import clip_title
from uploads import AUDIO_EXTS, UploadError, UploadStore, valid_id

# ── Load env ─────────────────────────────────────────────────────────────────
# override=True: .env is the source of truth for this app's config. Without
# it, a stray GOOGLE_API_KEY/OPENAI_API_KEY already exported in the shell
# (old export, shell profile, previous manual test) silently wins over
# whatever is in .env — editing .env then does nothing until you notice.
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(_ROOT, ".env"), override=True)
except ImportError:
    pass

# ── Make stdout/stderr writes non-fatal so print() never raises BrokenPipeError
# This affects all modules (editor.py, scoring.py, app_utils.py) since they all
# write to sys.stdout via print().  On Railway the log pipe can break mid-job,
# which would abort the render inside an except block before the fallback runs.
class _SafeStream:
    """Wraps a text stream so that BrokenPipeError / OSError on write is silently discarded."""
    def __init__(self, stream):
        self._s = stream
    def write(self, data):
        try:
            return self._s.write(data)
        except (BrokenPipeError, OSError):
            return 0
    def flush(self):
        try:
            return self._s.flush()
        except (BrokenPipeError, OSError):
            pass
    def __getattr__(self, attr):
        return getattr(self._s, attr)

sys.stdout = _SafeStream(sys.stdout)
sys.stderr = _SafeStream(sys.stderr)

# ── Suppress broken-pipe noise from uvicorn when clients disconnect early ─────
class _SuppressBrokenPipe(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return "Broken pipe" not in msg and "Connection reset by peer" not in msg

for _logger_name in ("uvicorn.error", "uvicorn.access", "asyncio"):
    logging.getLogger(_logger_name).addFilter(_SuppressBrokenPipe())

# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Keemography API", version="2.0.0")

# In production (Railway) the frontend is served at the same origin as the API,
# so CORS doesn't apply.  ALLOW_ALL_ORIGINS=true is a safety valve for custom
# domains or reverse-proxy setups.
_cors_origins: list[str] | str
_allow_all_origins = os.getenv("ALLOW_ALL_ORIGINS", "").lower() in ("1", "true", "yes")
if _allow_all_origins:
    _cors_origins = ["*"]
else:
    _extra = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
    _cors_origins = [
        "http://localhost:5173",   # Vite dev
        "http://localhost:5174",   # Vite dev (alt port)
        "http://localhost:3000",   # CRA / preview
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        *_extra,
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    # Wildcard origins must never be combined with credentials — that combo
    # lets any site make authenticated cross-origin requests on a user's behalf.
    allow_credentials=not _allow_all_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Job store (in memory, persisted to disk) ──────────────────────────────────
# { job_id: { status, progress, message, result_path, filename, error, events[],
#             params, plan, pool, ... } }
# Every status/plan change is written to JOBS_DIR/<id>.json so a restart
# doesn't lose finished renders or storyboards awaiting review. API keys are
# held only in memory (_job_secrets) and never written to disk.
_jobs: Dict[str, Dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_job_secrets: Dict[str, str] = {}
_PERSIST_SKIP = {"events"}


def _keep_seconds() -> int:
    """How long finished and failed videos stay available (KEEP_HOURS, default 2)."""
    try:
        return int(max(1.0, float(os.getenv("KEEP_HOURS", "2"))) * 3600)
    except ValueError:
        return 2 * 3600


_JOB_TTL_SEC = {
    "done": _keep_seconds(), "error": _keep_seconds(),
    "planned": max(12 * 3600, _keep_seconds()),
    "uploading": 3 * 24 * 3600,     # clips still on their way from a phone
}
_UPLOAD_TTL_SEC = 24 * 3600
_uploads = UploadStore()


def _jobs_dir() -> str:
    d = os.getenv("JOBS_DIR")
    if not d:
        from cache import cache_dir
        d = os.path.join(cache_dir(), "jobs")
    os.makedirs(d, exist_ok=True)
    return d


def _persist(job_id: str) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return
        snapshot = {k: v for k, v in job.items() if k not in _PERSIST_SKIP}
    try:
        path = os.path.join(_jobs_dir(), f"{job_id}.json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, default=str)
        os.replace(tmp, path)
    except Exception as e:
        logging.warning("[JOBS] persist failed for %s: %r", job_id, e)


def _forget_job_file(job_id: str) -> None:
    try:
        os.remove(os.path.join(_jobs_dir(), f"{job_id}.json"))
    except OSError:
        pass


def _load_persisted_jobs() -> None:
    """Restore jobs from disk at startup. Jobs that were mid-flight when the
    server stopped become 'planned' if their storyboard exists (re-renderable)
    or 'error' otherwise."""
    try:
        names = [n for n in os.listdir(_jobs_dir()) if n.endswith(".json")]
    except OSError:
        return
    restored = 0
    for name in names:
        try:
            with open(os.path.join(_jobs_dir(), name), "r", encoding="utf-8") as f:
                job = json.load(f)
        except Exception:
            continue
        job_id = name[:-5]
        job["events"] = []
        if job.get("status") in ("pending", "running", "analyzing", "rendering"):
            if job.get("plan"):
                job["status"] = "planned"
                job["message"] = "Server restarted — review the storyboard and render again."
            else:
                job["status"] = "error"
                job["error"] = "Server restarted while this job was running — please try again."
                job["ended_at"] = time.time()
        if job.get("status") == "done" and not (job.get("result_path") and os.path.exists(job["result_path"])):
            job["status"] = "error"
            job["error"] = "The rendered file is no longer on disk — please render again."
        _jobs[job_id] = job
        restored += 1
    if restored:
        logging.info("[JOBS] Restored %d persisted job(s)", restored)


_load_persisted_jobs()


def _temp_sweeper() -> None:
    """Every 30 min: evict expired jobs (see _JOB_TTL_SEC) and delete orphaned
    temp media older than 2 h that no live job still references."""
    import glob
    while True:
        time.sleep(30 * 60)
        try:
            now = time.time()
            stale = []
            with _jobs_lock:
                for jid, job in _jobs.items():
                    ttl = _JOB_TTL_SEC.get(job.get("status"))
                    if ttl and job.get("ended_at", job.get("created_at", 0)) < now - ttl:
                        stale.append(jid)
                for jid in stale:
                    job = _jobs.pop(jid, None) or {}
                    _job_secrets.pop(jid, None)
                    for p in [job.get("result_path"), *(job.get("thumbs") or {}).values()]:
                        if not p:
                            continue
                        try:
                            os.remove(p)
                        except OSError:
                            pass
            for jid in stale:
                _forget_job_file(jid)
            if stale:
                logging.info("[SWEEP] Evicted %d job(s)", len(stale))

            protected: set = set()
            with _jobs_lock:
                for job in _jobs.values():
                    for key in ("result_path", "music_path"):
                        if job.get(key):
                            protected.add(job[key])
                    protected.update(job.get("clip_paths", []))
                    protected.update(job.get("upload_ids", []))
            cutoff = now - 2 * 3600
            removed = 0
            for pattern in ("*.mp4", "*.MP4", "*.mov", "*.MOV", "*.wav", "*.mp3", "*.jpg"):
                for path in glob.glob(os.path.join(tempfile.gettempdir(), "tmp" + pattern)):
                    if path in protected:
                        continue
                    try:
                        if os.path.getmtime(path) < cutoff:
                            os.remove(path)
                            removed += 1
                    except Exception:
                        pass
            removed += _uploads.sweep(protected, _UPLOAD_TTL_SEC)
            if removed:
                logging.info("[SWEEP] Removed %d orphaned temp file(s)", removed)
        except Exception as _sweep_exc:
            logging.warning("[SWEEP] Error: %s", repr(_sweep_exc))


_sweeper_thread = threading.Thread(target=_temp_sweeper, daemon=True, name="temp-sweeper")
_sweeper_thread.start()


def _get_env_key() -> Optional[str]:
    return os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")


def _default_engine() -> str:
    """The free AI when it's ready, unless AI_ENGINE says otherwise."""
    chosen = (os.getenv("AI_ENGINE") or "").strip().lower()
    if chosen in ("mac", "gpt"):
        return chosen
    return "gpt" if local_ai.problem() else "mac"


def _pick_engine(asked: Any) -> str:
    """The engine for a new video. Refuses "mac" when it can't run, because
    switching to GPT by itself would spend money nobody agreed to."""
    engine = str(asked or "").strip().lower() or _default_engine()
    if engine not in ("mac", "gpt"):
        raise HTTPException(400, "engine must be mac or gpt")
    if engine == "mac" and (problem := local_ai.problem()):
        raise HTTPException(409, problem)
    return engine


def _ai_key(job_id: str) -> Optional[str]:
    """What this job's AI calls are made with."""
    with _jobs_lock:
        params = (_jobs.get(job_id) or {}).get("params") or {}
    if params.get("engine") == "mac":
        return local_ai.LOCAL_KEY
    return _job_secrets.get(job_id) or _get_env_key()


def _is_within_temp_dir(path: str) -> bool:
    """True if `path` resolves to somewhere inside the system temp dir.

    All upload endpoints (/api/upload/*, /api/fetch-url) write clips and music
    to tempfile.NamedTemporaryFile() in the system temp dir. Generation only
    ever needs to read files the server itself created there — never arbitrary
    client-supplied filesystem paths.
    """
    try:
        real = os.path.realpath(path)
        tmp = os.path.realpath(tempfile.gettempdir())
        return real == tmp or real.startswith(tmp + os.sep)
    except Exception:
        return False


def _is_safe_fetch_url(url: str) -> bool:
    """Reject URLs that resolve to private / loopback / link-local / reserved
    addresses, so /api/fetch-url can't be used to make the server probe internal
    services or cloud metadata endpoints (SSRF guard)."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False
        host = parsed.hostname
        if not host:
            return False
        for info in socket.getaddrinfo(host, None):
            ip = ipaddress.ip_address(info[4][0])
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_reserved
                or ip.is_multicast
                or ip.is_unspecified
            ):
                return False
        return True
    except Exception:
        return False


def _check_job_owner(job: dict, session_id: Optional[str]) -> bool:
    """True if `session_id` matches the opaque per-browser token that created
    this job. Jobs are bound to whoever started them so a leaked job_id alone
    isn't enough to view, download, or delete someone else's job."""
    owner = job.get("owner_session")
    return bool(owner) and owner == session_id


def _emit(job_id: str, progress: int, message: str) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job:
            job["progress"] = progress
            job["message"] = message
            job["events"].append(json.dumps({"progress": progress, "message": message}))


def _build_ab_report(scored_gemini: List[dict], scored_gpt4o: List[dict]) -> str:
    """Markdown side-by-side of the two vision analysis paths: which clips each
    selected, in what order, with trim windows and best-moment/emotional-peak
    timestamps. Pure function — unit-testable without a job."""
    def _index(scored):
        return {os.path.basename(d.get("path", "")): (i, d) for i, d in enumerate(scored)}

    a, b = _index(scored_gemini), _index(scored_gpt4o)
    names = sorted(set(a) | set(b))

    def _fmt(v, nd=1):
        return "—" if v is None else f"{float(v):.{nd}f}"

    def _side_cells(side, name):
        if name not in side:
            return ["dropped", "—", "—", "—", "—", "—"]
        i, d = side[name]
        trim = (f"{_fmt(d.get('trim_start_sec'))}–{_fmt(d.get('trim_end_sec'))}s"
                if d.get("trim_start_sec") is not None else "—")
        return [f"#{i + 1}", str(d.get("narrative_role", "?")), trim,
                _fmt(d.get("best_moment_sec")), _fmt(d.get("emotional_peak_sec")),
                f"{float(d.get('visual_score') or 0):.2f}"]

    lines = [
        "# Vision A/B report — A: Gemini video-native  |  B: GPT stills",
        "",
        f"Clips in either edit: {len(names)}  ·  selected by A: {len(scored_gemini)}"
        f"  ·  selected by B: {len(scored_gpt4o)}",
        "",
        "| clip | A order | A role | A trim | A best | A peak | A score "
        "| B order | B role | B trim | B best | B peak | B score |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n in names:
        lines.append("| " + " | ".join([n] + _side_cells(a, n) + _side_cells(b, n)) + " |")
    lines += [
        "",
        "## Final sequences",
        "",
        "**A — Gemini (used for this render):** "
        + " → ".join(os.path.basename(d.get("path", "")) for d in scored_gemini),
        "",
        "**B — GPT stills:** "
        + " → ".join(os.path.basename(d.get("path", "")) for d in scored_gpt4o),
        "",
    ]
    return "\n".join(lines)


# =============================================================================
#  UPLOAD ENDPOINTS
# =============================================================================

# Max size per multipart field (for small direct uploads, e.g. music)
_MAX_UPLOAD_BYTES = 20 * 1024 * 1024 * 1024

# In-flight chunked uploads: upload_id -> {path, fh, total, received, filename, size}
_chunk_uploads: Dict[str, Any] = {}
_chunk_lock = threading.Lock()


@app.post("/api/upload/chunk")
async def upload_chunk(request: Request):
    """
    Receive one chunk of a multi-part file upload.
    Each chunk is at most ~55 MB so it completes well within proxy timeouts.
    Fields:  upload_id, chunk_index (int), total_chunks (int), filename, chunk (file)
    """
    from starlette.requests import ClientDisconnect
    try:
        form = await request.form(
            max_files=1,
            max_fields=10,
            max_part_size=60 * 1024 * 1024,  # 60 MB ceiling per chunk
        )
    except ClientDisconnect:
        raise HTTPException(408, "Connection dropped during chunk upload — please retry.")

    upload_id = str(form.get("upload_id") or "")
    chunk_index = int(form.get("chunk_index", 0))
    total_chunks = int(form.get("total_chunks", 1))
    filename = str(form.get("filename") or "clip.mp4")
    chunk_field = form.get("chunk")

    if not upload_id or chunk_field is None or not hasattr(chunk_field, "read"):
        raise HTTPException(400, "Missing upload_id or chunk field")

    chunk_data = await chunk_field.read()

    with _chunk_lock:
        if upload_id not in _chunk_uploads:
            suffix = os.path.splitext(filename)[-1] or ".mp4"
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            _chunk_uploads[upload_id] = {
                "path": tmp.name,
                "fh": tmp,
                "total": total_chunks,
                "received": set(),
                "filename": filename,
                "size": 0,
            }
        entry = _chunk_uploads[upload_id]
        entry["fh"].write(chunk_data)
        entry["received"].add(chunk_index)
        entry["size"] += len(chunk_data)

    return {"upload_id": upload_id, "chunk": chunk_index}


@app.post("/api/upload/finalize")
async def finalize_upload(body: dict):
    """Close and register a completed chunked upload; return file info."""
    upload_id = str(body.get("upload_id") or "")
    with _chunk_lock:
        entry = _chunk_uploads.pop(upload_id, None)
    if not entry:
        raise HTTPException(404, "Upload ID not found or already finalised")
    try:
        entry["fh"].close()
    except Exception:
        pass
    if len(entry["received"]) != entry["total"]:
        raise HTTPException(400, f"Incomplete upload: got {len(entry['received'])}/{entry['total']} chunks")
    return {"name": entry["filename"], "path": entry["path"], "size": entry["size"]}


def _upload_call(fn, *args):
    try:
        return fn(*args)
    except UploadError as e:
        raise HTTPException(e.status, e.message)


@app.post("/api/uploads")
async def create_upload(body: dict):
    """Register a resumable upload. Safe to repeat: returns the parts already here."""
    try:
        size, part_size = int(body.get("size") or 0), int(body.get("part_size") or 0)
    except (TypeError, ValueError):
        raise HTTPException(400, "size and part_size must be numbers")
    return _upload_call(_uploads.create, body.get("upload_id"), str(body.get("filename") or ""),
                        size, part_size, str(body.get("session_id") or ""))


@app.get("/api/uploads/{upload_id}")
async def upload_state(upload_id: str, session_id: Optional[str] = None):
    return _upload_call(_uploads.get, upload_id, session_id)


@app.put("/api/uploads/{upload_id}/parts/{index}")
async def upload_part(upload_id: str, index: int, request: Request, session_id: Optional[str] = None):
    """Store one part (raw bytes) at its place in the file."""
    from starlette.requests import ClientDisconnect
    path, offset, length = _upload_call(_uploads.part_slot, upload_id, session_id, index)
    if _uploads.is_received(upload_id, index):
        # A repeat of a finished part: accept it without touching the file,
        # which a running job may already be reading.
        async for _ in request.stream():
            pass
        return _upload_call(_uploads.get, upload_id, session_id)
    written = 0
    try:
        with open(path, "r+b") as f:
            f.seek(offset)
            async for chunk in request.stream():
                if written + len(chunk) > length:
                    raise HTTPException(400, "Part is larger than expected")
                await asyncio.to_thread(f.write, chunk)
                written += len(chunk)
    except ClientDisconnect:
        raise HTTPException(408, "Connection dropped, please resend this part")
    except FileNotFoundError:
        raise HTTPException(404, "Upload not found")
    if written != length:
        raise HTTPException(400, f"Incomplete part: got {written} of {length} bytes")
    state = _upload_call(_uploads.mark, upload_id, index)
    if state["complete"]:
        _start_ready_projects()
    return state


@app.post("/api/upload/clips")
async def upload_clips(request: Request):
    """Legacy single-shot upload (small files / music).  Large files use /upload/chunk."""
    from starlette.requests import ClientDisconnect
    try:
        form = await request.form(
            max_files=500,
            max_fields=500,
            max_part_size=_MAX_UPLOAD_BYTES,
        )
    except ClientDisconnect:
        raise HTTPException(408, "Connection dropped during upload — please use chunked upload for large files.")
    saved = []
    for field_name, f in form.multi_items():
        if not hasattr(f, "filename"):  # skip plain text fields
            continue
        suffix = os.path.splitext(f.filename or "clip")[-1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            size = 0
            chunk_size = 8 * 1024 * 1024  # 8 MB read buffer
            while True:
                chunk = await f.read(chunk_size)
                if not chunk:
                    break
                tmp.write(chunk)
                size += len(chunk)
            saved.append({"name": f.filename, "path": tmp.name, "size": size})
    if not saved:
        raise HTTPException(400, "No video files received")
    return {"clips": saved}


@app.post("/api/upload/music")
async def upload_music(request: Request):
    """Save an uploaded music file to a temp path; return the path."""
    form = await request.form(
        max_files=1,
        max_fields=5,
        max_part_size=_MAX_UPLOAD_BYTES,
    )
    f = form.get("file")
    if f is None or not hasattr(f, "filename"):
        raise HTTPException(400, "No music file received")
    suffix = os.path.splitext(f.filename or "music")[-1] or ".mp3"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        size = 0
        chunk_size = 4 * 1024 * 1024  # 4 MB chunks
        while True:
            chunk = await f.read(chunk_size)
            if not chunk:
                break
            tmp.write(chunk)
            size += len(chunk)
        path = tmp.name
    # AI music analysis: find the best segment matching the user's target
    # duration. The frontend sends its current target with the upload; 45s
    # remains the default for older clients (optional field — API compatible).
    try:
        from music import analyze_music_for_trim
        try:
            _target = float(form.get("target_duration_sec") or 45.0)
        except (TypeError, ValueError):
            _target = 45.0
        _target = max(5.0, min(600.0, _target))
        analysis = analyze_music_for_trim(path, target_duration_sec=_target)
    except Exception as _ae:
        logging.warning("[MUSIC] Analysis failed: %s", repr(_ae))
        analysis = {"duration": 0.0, "suggested_start": 0.0, "suggested_end": 0.0, "energy_peaks": []}
    return {"name": f.filename, "path": path, "size": size, "analysis": analysis}


@app.post("/api/fetch-url")
async def fetch_url(body: dict):
    """Download a video from a URL (Drive / Dropbox / direct) and return the temp path."""
    url = (body.get("url") or "").strip()
    if not url:
        raise HTTPException(400, "No URL provided")
    direct = normalize_drive_dropbox(url)
    if not _is_safe_fetch_url(direct):
        raise HTTPException(400, "URL not allowed")
    try:
        with requests.get(direct, stream=True, timeout=1200) as r:
            r.raise_for_status()
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                for chunk in r.iter_content(chunk_size=16 * 1024 * 1024):
                    if chunk:
                        tmp.write(chunk)
                path = tmp.name
        return {"name": os.path.basename(url), "path": path, "size": os.path.getsize(path)}
    except Exception as e:
        raise HTTPException(500, f"Download failed: {e}")


# =============================================================================
#  GENERATION JOB
#
#  Two phases:
#    analyse  transcribe → music structure → score/sequence → PLAN
#    render   [draft → Gemini critique → revise] → final render
#  With storyboard=true the job pauses between them in status "planned": the
#  browser shows the plan, the user reorders/locks/swaps/revises it, then
#  POST /api/render/{id} runs the render phase on their edited plan.
# =============================================================================

def _set(job_id: str, persist: bool = True, **fields) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return
        job.update(fields)
    if persist:
        _persist(job_id)


def _fail(job_id: str, message: str) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return
        job["status"] = "error"
        job["ended_at"] = time.time()
        job["error"] = message
        job["events"].append(json.dumps({"progress": -1, "message": f"Error: {message}"}))
    _persist(job_id)


def _use_gemini_transcripts() -> bool:
    return (os.getenv("TRANSCRIBER", "whisper").strip().lower() == "gemini"
            and bool(os.getenv("GOOGLE_API_KEY")))


def _analyze(job_id: str, params: dict, api_key: Optional[str]) -> None:
    """Phase 1: produce the edit plan + unused pool, stored on the job."""
    from music import music_structure
    from planner import assign_ids, entry_ref

    clip_paths: List[str] = params["clip_paths"]
    storyline: str = params["storyline"]
    tone: str = params.get("tone", "Cinematic")
    target = int(params.get("target_duration_sec", 45))

    _emit(job_id, 5, "Validating clips…")
    good, bad = filter_existing(clip_paths)
    if bad:
        logging.warning("[JOB %s] Skipping %d invalid path(s): %s", job_id, len(bad), bad[:5])
    if not good:
        raise ValueError("No usable clips found after validation.")

    local = local_ai.is_local(api_key)
    gemini_tx = _use_gemini_transcripts() and not local
    if gemini_tx:
        _emit(job_id, 12, "Transcripts will come from Gemini's video analysis…")
        transcriptions = [{"path": p, "text": "", "segments": [], "words": []} for p in good]
    else:
        _emit(job_id, 12, f"Listening to {len(good)} clip(s)…")

        def _on_progress(done: int, total: int):
            _emit(job_id, 12 + int((done / max(1, total)) * 33), f"Transcribing… ({done}/{total} chunks)")

        transcriptions = transcribe_videos_with_split(good, openai_api_key=api_key,
                                                      progress_callback=_on_progress)
        if not transcriptions:
            raise ValueError("Transcription failed for all clips.")

    music_profile = None
    if params.get("music_path"):
        music_profile = music_structure(params["music_path"], params.get("music_start_sec") or 0.0,
                                        params.get("music_end_sec"), target)
        if music_profile:
            _emit(job_id, 46, f"Music: {music_profile.get('tempo_bpm') or '?'} BPM, "
                              f"drops at {music_profile.get('drops_sec') or 'none'}s")

    n_clips = len(transcriptions)
    _emit(job_id, 47, f"Analyzing {n_clips} clip(s) with AI vision…")

    def _vision_progress(done: int, total: int, clip_name: str) -> None:
        _emit(job_id, 47 + int(19 * done / max(1, total)), f"Analyzing clip {done}/{total}: {clip_name}")

    score_kwargs = dict(
        priority_keywords=params.get("priority_keywords", []),
        exclude_keywords=params.get("exclude_keywords", []),
        tone=tone, target_duration_sec=target, openai_api_key=api_key,
        music_profile=music_profile, transcribe_with_gemini=gemini_tx,
    )
    analysis: dict = {}
    ab = os.getenv("VISION_AB_COMPARE", "").lower() in ("1", "true", "yes") and not local
    if ab and not os.getenv("GOOGLE_API_KEY"):
        logging.warning("[AB] VISION_AB_COMPARE set but GOOGLE_API_KEY missing — GPT path only")
        ab = False
    if ab:
        _emit(job_id, 47, "A/B: analyzing with Gemini video-native…")
        scored = score_clips_with_story(transcriptions, storyline, progress_callback=_vision_progress,
                                        vision_mode="gemini", analysis_out=analysis, **score_kwargs)
        _emit(job_id, 60, "A/B: analyzing with GPT…")
        scored_alt = score_clips_with_story(transcriptions, storyline, vision_mode="gpt4o", **score_kwargs)
        try:
            report_md = _build_ab_report(scored, scored_alt)
            with tempfile.NamedTemporaryFile(delete=False, suffix="_ab_vision.md", mode="w") as rf:
                rf.write(report_md)
            logging.info("[AB] Vision A/B report:\n%s", report_md)
            _emit(job_id, 66, f"A/B report saved: {rf.name}")
            _set(job_id, ab_report_path=rf.name)
        except Exception as exc:
            logging.warning("[AB] Report generation failed: %r", exc)
    else:
        scored = score_clips_with_story(transcriptions, storyline, progress_callback=_vision_progress,
                                        vision_mode="auto", analysis_out=analysis, **score_kwargs)
    gc.collect()

    plan = [e for e in (scored or []) if isinstance(e, dict) and e.get("path") and os.path.exists(e["path"])]
    if not plan:
        raise ValueError("Scoring produced no valid clip paths.")
    for i, e in enumerate(plan):
        e.setdefault("clip_index", i)
    pool = analysis.get("pool") or [dict(e) for e in plan]
    assign_ids(plan)
    _set(job_id, plan=plan, pool=pool, ai_plan_refs=[entry_ref(e) for e in plan],
         title=analysis.get("title"), beats=analysis.get("beats"), music_profile=music_profile)


def _choose_title(job_id: str, params: dict, api_key: Optional[str]) -> None:
    """The user's own title if they wrote one, otherwise one the AI bases on
    their prompt and the clips it picked."""
    from planner import suggest_title
    if not params.get("show_opening_card", True):
        return
    if params.get("title_text"):
        _set(job_id, title=params["title_text"])
        return
    _emit(job_id, 66, "Coming up with a title…")
    with _jobs_lock:
        plan = list(_jobs[job_id].get("plan") or [])
    title = suggest_title(plan, params.get("storyline", ""), params.get("tone"), api_key)
    if title:
        _set(job_id, title=title, title_ideas=[title])


def _render(job_id: str) -> None:
    """Phase 2: optional AI review loop, then the final render."""
    from planner import (critique_draft, critique_to_instruction, needs_revision,
                         revise_plan)

    with _jobs_lock:
        job = _jobs[job_id]
        params = dict(job["params"])
        plan = json.loads(json.dumps(job["plan"], default=str))
        pool = job.get("pool") or []
        title = job.get("title")
    api_key = _ai_key(job_id)
    google_key = None if local_ai.is_local(api_key) else os.getenv("GOOGLE_API_KEY")
    render_kwargs = dict(
        transition_duration=float(params.get("transition_duration", 0.3)),
        tone=params.get("tone", "Cinematic"),
        target_duration_sec=int(params.get("target_duration_sec", 45)),
        mix_original_audio=bool(params.get("mix_original_audio", False)),
        show_opening_card=bool(params.get("show_opening_card", True)),
        custom_music_path=params.get("music_path") or None,
        music_start_sec=float(params.get("music_start_sec") or 0.0),
        music_end_sec=(float(params["music_end_sec"]) if params.get("music_end_sec") is not None else None),
        title_text=title,
        aspect=params.get("aspect") or "auto",
    )

    review = None
    if params.get("review_pass") and google_key:
        _emit(job_id, 68, "AI review: rendering a quick draft…")
        draft_report: dict = {}
        draft_path = None
        try:
            draft_path = generate_video([e["path"] for e in plan], params["storyline"],
                                        plan_entries=plan, draft=True, report_out=draft_report,
                                        **render_kwargs)
            _emit(job_id, 76, "AI review: Gemini is watching the draft…")
            critique = critique_draft(draft_path, draft_report.get("timeline") or [],
                                      params["storyline"], params.get("tone"), google_key)
            review = {"critique": critique, "revised": False, "notes": None}
            if needs_revision(critique):
                _emit(job_id, 82, f"AI review: {len(critique['issues'])} issue(s) found "
                                  f"(score {critique.get('score')}) — revising the cut…")
                new_plan, notes = revise_plan(
                    plan, pool, critique_to_instruction(critique, draft_report.get("timeline") or []),
                    params["storyline"], params.get("tone"), int(params.get("target_duration_sec", 45)),
                    api_key)
                if new_plan is not plan:
                    plan = new_plan
                    review.update(revised=True, notes=notes)
                    _set(job_id, plan=plan)
            elif critique:
                _emit(job_id, 82, f"AI review: draft scored {critique.get('score')} — no changes needed")
        except Exception as exc:
            logging.warning("[REVIEW] review loop failed, rendering the plan as-is: %r", exc)
        finally:
            if draft_path and os.path.exists(draft_path):
                try:
                    os.remove(draft_path)
                except OSError:
                    pass
    elif params.get("review_pass"):
        _emit(job_id, 68, "AI review skipped: it needs Gemini")

    _emit(job_id, 85 if review else 70, "Rendering final video…")
    report: dict = {}
    final_path = generate_video([e["path"] for e in plan], params["storyline"],
                                plan_entries=plan, report_out=report, **render_kwargs)
    gc.collect()
    _emit(job_id, 100, "Done!")
    _set(job_id,
         status="done", ended_at=time.time(), result_path=final_path,
         filename=f"keemography_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
         review=review, timeline=report.get("timeline"), rendered_plan=plan,
         clip_analysis=[{
             "name": os.path.basename(e.get("path", "")),
             "narrative_role": e.get("narrative_role", "development"),
             "shot_type": e.get("shot_type", "unknown"),
             "emotion": e.get("emotion", "neutral"),
             "visual_score": e.get("visual_score", 0.5),
             "description": e.get("description", ""),
             "arc_slot": e.get("arc_slot"),
         } for e in plan])


_ALERTS = {
    "planned": ("Storyboard ready", "Tap to review it and start the render."),
    "done": ("Your video is ready", "Tap to watch and save it."),
    "error": ("Your video needs attention", "Something went wrong. Tap to see what happened."),
}


def _alert(job_id: str) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id) or {}
        status, owner = job.get("status"), job.get("owner_session")
    if status in _ALERTS and owner:
        push.notify(owner, job_id, *_ALERTS[status])


def _job_thread(job_id: str, phase: str) -> None:
    """Background thread wrapper: runs analyse and/or render with error capture."""
    try:
        with _jobs_lock:
            params = dict(_jobs[job_id]["params"])
        if phase == "analyze":
            _set(job_id, status="running")
            if params.get("music_path") and params.pop("music_auto_trim", False):
                from editor import analyze_music_for_trim
                _emit(job_id, 3, "Finding the best part of the song…")
                trim = analyze_music_for_trim(
                    params["music_path"], target_duration_sec=float(params["target_duration_sec"])) or {}
                if trim.get("duration"):
                    params["music_start_sec"] = trim.get("suggested_start") or 0.0
                    params["music_end_sec"] = trim.get("suggested_end")
                _set(job_id, params=params)
            api_key = _ai_key(job_id)
            if local_ai.is_local(api_key) and (problem := local_ai.problem()):
                raise RuntimeError(problem)
            _analyze(job_id, params, api_key)
            _choose_title(job_id, params, api_key)
            if params.get("storyboard"):
                _emit(job_id, 67, "Storyboard ready — review it before rendering")
                _set(job_id, status="planned", ended_at=time.time())
                _alert(job_id)
                return
        else:
            _set(job_id, status="running")
        _render(job_id)
        _alert(job_id)
    except BrokenPipeError:
        with _jobs_lock:
            rp = (_jobs.get(job_id) or {}).get("result_path")
        if rp and os.path.exists(rp):
            _set(job_id, status="done", ended_at=time.time())
        else:
            _fail(job_id, "Rendering failed — please try again")
    except Exception as e:
        import traceback
        logging.error("[JOB %s] ERROR:\n%s", job_id, traceback.format_exc())
        _fail(job_id, str(e))
        _alert(job_id)


def _run_job(job_id: str, params: dict) -> None:
    """Back-compat entry point: analyse then render (or pause for storyboard)."""
    with _jobs_lock:
        _jobs[job_id]["params"] = params
    if params.get("api_key"):
        _job_secrets[job_id] = params["api_key"]
    _job_thread(job_id, "analyze")


def _blank_job(params: dict, session_id: Optional[str], **extra) -> dict:
    return {
        "status": "pending",
        "progress": 0,
        "message": "Queued…",
        "result_path": None,
        "filename": None,
        "error": None,
        "events": [],
        "clip_analysis": [],
        "owner_session": session_id,
        "created_at": time.time(),
        "clip_paths": params["clip_paths"],      # protects inputs from the temp sweeper
        "music_path": params["music_path"],
        "params": params,
        "thumbs": {},
        **extra,
    }


_ASPECTS = ("auto", "16:9", "9:16", "1:1", "4:5")


@app.post("/api/generate")
async def start_generate(
    clip_paths: str = Form(...),               # JSON array of strings
    storyline: str = Form(...),
    tone: str = Form("Cinematic"),
    target_duration_sec: int = Form(45),
    transition_duration: float = Form(0.3),
    mix_original_audio: bool = Form(False),
    show_opening_card: bool = Form(True),
    music_path: Optional[str] = Form(None),
    music_start_sec: float = Form(0.0),
    music_end_sec: Optional[float] = Form(None),
    priority_keywords: str = Form(""),
    exclude_keywords: str = Form(""),
    api_key: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None),
    storyboard: bool = Form(False),            # pause for review before rendering
    review_pass: bool = Form(False),           # draft → Gemini critique → revise → render
    aspect: str = Form("auto"),                # auto | 16:9 | 9:16 | 1:1 | 4:5
    title_text: str = Form(""),                # the user's own title; empty = the AI writes it
    engine: str = Form(""),                    # mac (free) | gpt (paid); empty = whichever is set up
):
    """Start a generation job; return job_id immediately."""
    try:
        paths: List[str] = json.loads(clip_paths)
    except json.JSONDecodeError:
        raise HTTPException(400, "clip_paths must be a valid JSON array")
    if not paths:
        raise HTTPException(400, "At least one clip path is required")
    if not all(isinstance(p, str) and _is_within_temp_dir(p) for p in paths):
        raise HTTPException(400, "Invalid clip path")
    if music_path and not _is_within_temp_dir(music_path):
        raise HTTPException(400, "Invalid music path")
    if not storyline.strip():
        raise HTTPException(400, "storyline is required")
    if aspect not in _ASPECTS:
        raise HTTPException(400, "aspect must be auto, 16:9, 9:16, 1:1 or 4:5")

    job_id = str(uuid.uuid4())
    params = {
        "clip_paths": paths,
        "storyline": storyline,
        "tone": tone,
        "target_duration_sec": target_duration_sec,
        "transition_duration": transition_duration,
        "mix_original_audio": mix_original_audio,
        "show_opening_card": show_opening_card,
        "music_path": music_path,
        "music_start_sec": music_start_sec,
        "music_end_sec": music_end_sec,
        "priority_keywords": [k.strip() for k in priority_keywords.split(",") if k.strip()],
        "exclude_keywords": [k.strip() for k in exclude_keywords.split(",") if k.strip()],
        "storyboard": storyboard,
        "review_pass": review_pass,
        "aspect": aspect,
        "title_text": clip_title(title_text),
        "engine": await asyncio.to_thread(_pick_engine, engine),
    }
    with _jobs_lock:
        _jobs[job_id] = _blank_job(params, session_id)
    if api_key:
        _job_secrets[job_id] = api_key
    _persist(job_id)
    threading.Thread(target=_job_thread, args=(job_id, "analyze"), daemon=True).start()
    return {"job_id": job_id}


def _start_ready_projects() -> None:
    """Start every waiting project whose clips have all arrived. The phone
    doesn't have to be awake, or even connected, for this."""
    with _jobs_lock:
        waiting = [(jid, j["owner_session"], list(j["upload_ids"]), j.get("music_upload_id"))
                   for jid, j in _jobs.items() if j.get("status") == "uploading"]
    for jid, owner, clip_ids, music_id in waiting:
        try:
            clips = [_uploads.get(u, owner) for u in clip_ids]
            music = _uploads.get(music_id, owner) if music_id else None
        except UploadError:
            continue
        if not all(u["complete"] for u in clips) or (music and not music["complete"]):
            continue
        with _jobs_lock:
            job = _jobs.get(jid)
            if not job or job["status"] != "uploading":
                continue                      # another request got here first
            paths = [u["path"] for u in clips]
            music_path = music["path"] if music else None
            job.update(status="pending", message="Queued…", clip_paths=paths, music_path=music_path,
                       params={**job["params"], "clip_paths": paths, "music_path": music_path,
                               "music_auto_trim": bool(music)})
        _persist(jid)
        threading.Thread(target=_job_thread, args=(jid, "analyze"), daemon=True).start()


@app.post("/api/projects")
async def create_project(body: dict):
    """Queue a video before its clips have arrived. Editing starts by itself
    once the last clip is in. Safe to repeat with the same project_id."""
    project_id, session_id = body.get("project_id"), str(body.get("session_id") or "")
    if not valid_id(project_id) or not session_id:
        raise HTTPException(400, "project_id and session_id are required")
    with _jobs_lock:
        existing = _jobs.get(project_id)
    if existing:
        if not _check_job_owner(existing, session_id):
            raise HTTPException(409, "This project_id is already used")
        return {"job_id": project_id}

    storyline = str(body.get("storyline") or "").strip()
    clip_ids, music_id = body.get("upload_ids"), body.get("music_upload_id")
    aspect = body.get("aspect") or "auto"
    if not storyline:
        raise HTTPException(400, "storyline is required")
    if aspect not in _ASPECTS:
        raise HTTPException(400, "aspect must be auto, 16:9, 9:16, 1:1 or 4:5")
    if not isinstance(clip_ids, list) or not clip_ids or len(clip_ids) > 500:
        raise HTTPException(400, "At least one clip is required")
    for u in clip_ids:
        if os.path.splitext(_upload_call(_uploads.get, u, session_id)["path"])[1] in AUDIO_EXTS:
            raise HTTPException(400, "Clips must be videos")
    if music_id:
        if os.path.splitext(_upload_call(_uploads.get, music_id, session_id)["path"])[1] not in AUDIO_EXTS:
            raise HTTPException(400, "Music must be an audio file")
    try:
        target = int(body.get("target_duration_sec") or 45)
        transition = float(body.get("transition_duration", 0.3))
    except (TypeError, ValueError):
        raise HTTPException(400, "Durations must be numbers")
    params = {
        "clip_paths": [], "storyline": storyline, "tone": str(body.get("tone") or "Cinematic"),
        "target_duration_sec": target, "transition_duration": transition,
        "mix_original_audio": bool(body.get("mix_original_audio", False)),
        "show_opening_card": bool(body.get("show_opening_card", True)),
        "music_path": None, "music_start_sec": 0.0, "music_end_sec": None,
        "priority_keywords": [], "exclude_keywords": [],
        "storyboard": bool(body.get("storyboard", False)),
        "review_pass": bool(body.get("review_pass", False)), "aspect": aspect,
        "title_text": clip_title(body.get("title_text")),
        "engine": await asyncio.to_thread(_pick_engine, body.get("engine")),
    }
    job = _blank_job(params, session_id, upload_ids=clip_ids, music_upload_id=music_id)
    job.update(status="uploading", message="Waiting for your clips…")
    with _jobs_lock:
        _jobs.setdefault(project_id, job)
    _persist(project_id)
    _start_ready_projects()
    return {"job_id": project_id}


@app.get("/api/engines")
async def engines():
    """Which AI can edit right now: the free one on this Mac, or paid GPT."""
    problem = await asyncio.to_thread(local_ai.problem)
    return {"default": await asyncio.to_thread(_default_engine),
            "mac": {"ready": problem is None, "problem": problem},
            "gpt": {"ready": bool(_get_env_key())}}


@app.get("/api/jobs")
async def list_jobs(session_id: Optional[str] = None):
    """This phone's or browser's recent videos, newest first."""
    with _jobs_lock:
        mine = [(jid, dict(j)) for jid, j in _jobs.items() if _check_job_owner(j, session_id)]
    mine.sort(key=lambda x: x[1].get("created_at", 0), reverse=True)
    return {"jobs": [{
        "job_id": jid, "status": j["status"], "progress": j.get("progress", 0),
        "message": j.get("message", ""), "error": j.get("error"),
        "title": j.get("title") or (j.get("params") or {}).get("storyline", "")[:80],
        "created_at": j.get("created_at"),
    } for jid, j in mine[:30]]}


@app.get("/api/push/key")
async def push_key():
    try:
        return {"key": await asyncio.to_thread(push.public_key)}
    except Exception as e:
        logging.warning("[PUSH] unavailable: %r", e)
        raise HTTPException(503, "Alerts are not available")


@app.post("/api/push/subscribe")
async def push_subscribe(body: dict):
    try:
        push.subscribe(str(body.get("session_id") or ""), body.get("subscription"))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


def _owned_job(job_id: str, session_id: Optional[str]) -> dict:
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job or not _check_job_owner(job, session_id):
        raise HTTPException(404, "Job not found")
    return job


def _plan_payload(job: dict) -> dict:
    from planner import client_view, unused_pool
    tone = (job.get("params") or {}).get("tone")
    plan = job.get("plan") or []
    pool = job.get("pool") or []
    return {
        "status": job.get("status"),
        "title": job.get("title"),
        "show_opening_card": bool((job.get("params") or {}).get("show_opening_card", True)),
        "plan": [client_view(e, tone) for e in plan],
        "pool": [client_view(p, tone, include_moments=True) for p in unused_pool(plan, pool)],
        "target_duration_sec": (job.get("params") or {}).get("target_duration_sec"),
        "music_profile": job.get("music_profile"),
        "notes": job.get("revision_notes"),
        "review": job.get("review"),
    }


@app.get("/api/plan/{job_id}")
async def get_plan(job_id: str, session_id: Optional[str] = None):
    job = _owned_job(job_id, session_id)
    if not job.get("plan"):
        raise HTTPException(409, "No plan yet")
    return _plan_payload(job)


@app.get("/api/thumb/{job_id}/{ref}")
async def get_thumb(job_id: str, ref: str, session_id: Optional[str] = None):
    """JPEG still of a plan/pool item at its best moment."""
    from planner import parse_ref, moment_entry, thumb_time
    job = _owned_job(job_id, session_id)
    pr = parse_ref(ref.split("#")[0])
    pool_by_index = {int(p["clip_index"]): p for p in (job.get("pool") or []) if "clip_index" in p}
    if not pr or pr[0] not in pool_by_index:
        raise HTTPException(404, "Unknown clip")
    cached = (job.get("thumbs") or {}).get(ref)
    if cached and os.path.exists(cached):
        return FileResponse(cached, media_type="image/jpeg")
    entry = moment_entry(pool_by_index[pr[0]], pr[1]) or pool_by_index[pr[0]]
    for e in job.get("plan") or []:
        if e.get("id") == ref or e.get("ref") == ref:
            entry = e
            break
    if not _is_within_temp_dir(entry.get("path", "")) or not os.path.exists(entry.get("path", "")):
        raise HTTPException(404, "Source clip missing")
    from planner import extract_thumbnail
    out = tempfile.NamedTemporaryFile(delete=False, suffix="_thumb.jpg").name
    ok = await asyncio.to_thread(extract_thumbnail, entry["path"], thumb_time(entry), out)
    if not ok:
        raise HTTPException(500, "Thumbnail failed")
    with _jobs_lock:
        job.setdefault("thumbs", {})[ref] = out
    return FileResponse(out, media_type="image/jpeg")


def _items_from_body(body: dict) -> List[dict]:
    items = body.get("items")
    if not isinstance(items, list) or not items:
        raise HTTPException(400, "items must be a non-empty list of {ref, locked}")
    if len(items) > 400:
        raise HTTPException(400, "Too many items")
    return items


@app.post("/api/revise/{job_id}")
async def revise(job_id: str, body: dict):
    """Apply the user's storyboard edits, then a natural-language change."""
    from planner import apply_client_edit, revise_plan
    job = _owned_job(job_id, body.get("session_id"))
    if job.get("status") not in ("planned", "done", "error") or not job.get("plan"):
        raise HTTPException(409, "This job has no editable storyboard right now")
    instruction = str(body.get("instruction") or "").strip()
    try:
        plan = apply_client_edit(_items_from_body(body), job["plan"], job.get("pool") or [])
    except ValueError as e:
        raise HTTPException(400, str(e))
    params = job.get("params") or {}
    notes = None
    if instruction:
        plan, notes = await asyncio.to_thread(
            revise_plan, plan, job.get("pool") or [], instruction, params.get("storyline", ""),
            params.get("tone"), int(params.get("target_duration_sec", 45)),
            _ai_key(job_id))
    _set(job_id, plan=plan, revision_notes=notes)
    with _jobs_lock:
        job = _jobs[job_id]
    return _plan_payload(job)


@app.post("/api/title/{job_id}")
async def new_title(job_id: str, body: dict):
    """A fresh AI title for the storyboard as it stands on the user's screen."""
    from planner import apply_client_edit, suggest_title
    job = _owned_job(job_id, body.get("session_id"))
    if job.get("status") not in ("planned", "done", "error") or not job.get("plan"):
        raise HTTPException(409, "This video can't be retitled right now")
    try:
        plan = apply_client_edit(_items_from_body(body), job["plan"], job.get("pool") or [])
    except ValueError as e:
        raise HTTPException(400, str(e))
    api_key = _ai_key(job_id)
    if not api_key:
        raise HTTPException(503, "AI titles need an OpenAI key")
    params = job.get("params") or {}
    ideas = list(job.get("title_ideas") or [])
    current = [str(t) for t in (job.get("title"), body.get("current")) if t]
    title = await asyncio.to_thread(suggest_title, plan, params.get("storyline", ""),
                                    params.get("tone"), api_key, ideas + current)
    if not title:
        raise HTTPException(502, "The AI couldn't come up with a new title. Try again.")
    # A finished video keeps its title until it is rendered with the new one.
    _set(job_id, title_ideas=(ideas + [title])[-30:],
         **({"title": title} if job.get("status") == "planned" else {}))
    return {"title": title}


@app.post("/api/render/{job_id}")
async def render_plan(job_id: str, body: dict):
    """Render the (possibly edited) storyboard."""
    from planner import apply_client_edit, feedback_from_edit
    job = _owned_job(job_id, body.get("session_id"))
    if job.get("status") not in ("planned", "done", "error") or not job.get("plan"):
        raise HTTPException(409, "This job has no storyboard to render")
    try:
        plan = apply_client_edit(_items_from_body(body), job["plan"], job.get("pool") or [])
    except ValueError as e:
        raise HTTPException(400, str(e))
    title = body.get("title")
    if not job.get("storyboard_feedback_logged"):
        try:
            ai_clips = {r.split(".")[0] for r in (job.get("ai_plan_refs") or [])}
            ai_plan = [e for e in (job.get("pool") or []) if f"c{e.get('clip_index')}" in ai_clips]
            n = feedback_from_edit(ai_plan, plan, job.get("pool") or [])
            logging.info("[FEEDBACK] Logged %d storyboard sample(s)", n)
            _set(job_id, persist=False, storyboard_feedback_logged=True)
        except Exception as e:
            logging.warning("[FEEDBACK] storyboard logging failed: %r", e)
    params = dict(job.get("params") or {})
    if "review_pass" in body:
        params["review_pass"] = bool(body.get("review_pass"))
    with _jobs_lock:
        job["events"] = []
    _set(job_id, plan=plan, params=params, status="running", progress=67, error=None,
         message="Rendering…", result_path=None,
         **({"title": clip_title(title)} if isinstance(title, str) and clip_title(title) else {}))
    threading.Thread(target=_job_thread, args=(job_id, "render"), daemon=True).start()
    return {"job_id": job_id, "status": "running"}


@app.post("/api/feedback/{job_id}")
async def post_feedback(job_id: str, body: dict):
    """Thumbs up/down on a finished edit — trains clip ranking."""
    from planner import feedback_from_rating
    job = _owned_job(job_id, body.get("session_id"))
    if job.get("status") != "done":
        raise HTTPException(409, "Only finished videos can be rated")
    rating = str(body.get("rating") or "").lower()
    if rating not in ("up", "down"):
        raise HTTPException(400, "rating must be 'up' or 'down'")
    n = feedback_from_rating(job.get("rendered_plan") or job.get("plan") or [],
                             job.get("pool") or [], rating == "up")
    _set(job_id, rating=rating)
    return {"recorded": n}


# =============================================================================
#  STATUS / EVENTS / DOWNLOAD
# =============================================================================

_TERMINAL = ("done", "error", "planned")


@app.get("/api/status/{job_id}")
async def get_status(job_id: str, session_id: Optional[str] = None):
    job = _owned_job(job_id, session_id)
    return {
        "status":       job["status"],
        "progress":     job.get("progress", 0),
        "message":      job.get("message", ""),
        "error":        job.get("error"),
        "has_result":   bool(job.get("result_path")),
        "has_plan":     bool(job.get("plan")),
        "clip_analysis": job.get("clip_analysis", []),
        "review":       job.get("review"),
        "rating":       job.get("rating"),
    }


@app.get("/api/events/{job_id}")
async def job_events(job_id: str, session_id: Optional[str] = None):
    """Server-Sent Events stream for live progress updates."""
    _owned_job(job_id, session_id)

    async def _generate():
        last_idx = 0
        last_ping = 0.0
        loop = asyncio.get_event_loop()
        try:
            while True:
                with _jobs_lock:
                    job = _jobs.get(job_id)
                    events = list(job["events"]) if job else []
                    status = job["status"] if job else None
                    error = job.get("error") if job else None
                if job is None:
                    yield f"data: {json.dumps({'error': 'not found'})}\n\n"
                    break
                if len(events) > last_idx:
                    for ev in events[last_idx:]:
                        yield f"data: {ev}\n\n"
                    last_idx = len(events)
                    last_ping = loop.time()
                if status in _TERMINAL:
                    yield f"data: {json.dumps({'done': True, 'status': status, 'error': error})}\n\n"
                    break
                if loop.time() - last_ping >= 15:
                    yield ": keepalive\n\n"
                    last_ping = loop.time()
                await asyncio.sleep(0.4)
        except (BrokenPipeError, GeneratorExit, ConnectionResetError):
            pass

    return StreamingResponse(_generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/wait/{job_id}")
async def wait_for_job(job_id: str, session_id: Optional[str] = None):
    """Answer once the job stops running. The iPhone app leaves this request
    with iOS, which wakes the app when the answer arrives. Spaces sent in the
    meantime keep the connection open and are ignored by JSON readers."""
    _owned_job(job_id, session_id)

    async def _hold():
        quiet = 0.0
        while True:
            with _jobs_lock:
                job = _jobs.get(job_id)
                status = job["status"] if job else "error"
            if status in _TERMINAL:
                yield json.dumps({"job_id": job_id, "status": status})
                return
            await asyncio.sleep(1)
            quiet += 1
            if quiet >= 20:
                yield " "
                quiet = 0.0

    return StreamingResponse(_hold(), media_type="application/json",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/download/{job_id}")
async def download_result(job_id: str, session_id: Optional[str] = None):
    job = _owned_job(job_id, session_id)
    if job["status"] != "done":
        raise HTTPException(400, f"Job not complete (status: {job['status']})")
    result_path = job.get("result_path")
    if not result_path or not os.path.exists(result_path):
        raise HTTPException(404, "Output file not found on disk")
    return FileResponse(result_path, media_type="video/mp4", filename=job.get("filename", "output.mp4"))


@app.delete("/api/job/{job_id}")
async def delete_job(job_id: str, session_id: Optional[str] = None):
    """Clean up a job, its output file and thumbnails."""
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job or not _check_job_owner(job, session_id):
            raise HTTPException(404, "Job not found")
        job = _jobs.pop(job_id, None)
        _job_secrets.pop(job_id, None)
    for p in [job.get("result_path"), *(job.get("thumbs") or {}).values()]:
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass
    _forget_job_file(job_id)
    return {"deleted": job_id}


# =============================================================================
#  HEALTH
# =============================================================================

_start_ready_projects()     # clips may have finished arriving just before a restart


@app.get("/api/health")
async def health():
    try:
        import feedback
        fb = feedback.stats()
    except Exception:
        fb = None
    return {
        "status": "ok",
        "api_key_set": bool(_get_env_key()),
        "google_key_set": bool(os.getenv("GOOGLE_API_KEY")),
        "transcriber": "gemini" if _use_gemini_transcripts() else "whisper",
        "feedback": fb,
        "python": sys.version,
    }


# =============================================================================
#  Serve React build (production)
#  Catch-all GET route instead of app.mount("/", StaticFiles(...)) so that
#  POST/PUT/DELETE requests always reach their API handlers first.
#  app.mount("/", StaticFiles(...)) intercepts ALL methods (returns 405 for
#  non-GET), which breaks POST endpoints like /api/upload/chunk.
# =============================================================================
_FRONTEND_DIST = os.path.join(_ROOT, "frontend", "dist")
_FRONTEND_DIST_REAL = os.path.realpath(_FRONTEND_DIST)

if os.path.isdir(_FRONTEND_DIST):
    # Serve static assets (js/css/img) for exact file matches
    app.mount("/assets", StaticFiles(directory=os.path.join(_FRONTEND_DIST, "assets")), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        """Serve the React SPA for all non-API GET requests."""
        # Never serve the SPA for /api/* — let those 404 naturally
        if full_path.startswith("api/") or full_path.startswith("api"):
            raise HTTPException(404, "Not found")
        # Resolve symlinks/.. and verify the result is still inside the dist
        # directory before serving — otherwise "../../.env" style requests
        # could read arbitrary files on the server (path traversal).
        candidate = os.path.realpath(os.path.join(_FRONTEND_DIST, full_path))
        is_inside = candidate == _FRONTEND_DIST_REAL or candidate.startswith(_FRONTEND_DIST_REAL + os.sep)
        if full_path and is_inside and os.path.isfile(candidate):
            return FileResponse(candidate)
        # SPA fallback — serve index.html for all client-side routes
        return FileResponse(os.path.join(_FRONTEND_DIST, "index.html"))
