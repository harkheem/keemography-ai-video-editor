# =============================
# editor.py
# =============================
"""Timeline assembly and render.

generate_video() turns an edit plan (ordered timeline entries from scoring /
the storyboard) into an MP4:

  load + reframe → allocate screen time → trim (speech-safe) → align cuts to
  the music (climax on the drop, cuts on downbeats/beats) → land on target
  duration → assemble with hard cuts / planned transitions → title card →
  music + dialogue mix (J/L-cuts) → encode → optional native-4K re-render.

The heavy lifting lives in small modules: allocation.py (duration math),
transition.py (effects + deterministic picking), speech.py (word-safe cuts,
J/L planning), music.py (beats/bars/drops), render_4k.py (4K replay).
"""

import gc
import os
import re
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

import allocation
import speech as speech_mod
from music import (  # noqa: F401  (re-exported for backwards compatibility)
    analyze_music,
    analyze_music_for_trim,
    detect_beats,
    _music_energy_and_beats,
)
from render_4k import (  # noqa: F401  (re-exported; tests import these from editor)
    _create_proxy,
    _ffmpeg_4k_render,
    _is_4k,
    _probe_resolution,
)
from title_card import render_title
from transition import apply_transition, list_available_transitions, pick_transitions

_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))

MIN_KEEP_SEC = 0.40
FLOOR = allocation.FLOOR
DEFAULT_TITLE = "KEEMOGRAPHY PRESENTS"

# fps, trim_mult, tdur_mult, motion_w, audio_w, music_vol
_TONE_PROFILES = {
    "energetic":   (30, 0.65, 0.45, 0.82, 0.12, 0.40),
    "epic":        (30, 0.85, 0.70, 0.72, 0.18, 0.35),
    "cinematic":   (24, 1.00, 1.00, 0.60, 0.30, 0.22),
    "sentimental": (24, 1.20, 1.40, 0.35, 0.55, 0.18),
    "calm":        (24, 1.35, 1.60, 0.30, 0.60, 0.15),
}
_RHYTHM_PAT: Dict[str, List[float]] = {
    "energetic":   [1.00, 0.80, 0.80, 1.35],
    "epic":        [0.80, 0.80, 1.60, 1.00],
    "cinematic":   [1.00, 1.00, 1.30, 1.00],
    "sentimental": [1.00, 1.10, 1.10, 1.50],
    "calm":        [1.15, 1.05, 1.25, 1.10],
}
_ROLE_WEIGHT = {"hook": 1.20, "payoff": 1.65, "turn": 1.15, "development": 0.90, "broll": 0.55}
_EMOTION_WEIGHT = {
    "dramatic": 1.30, "sad": 1.25, "inspiring": 1.20, "exciting": 1.10,
    "tense": 1.10, "happy": 1.00, "calm": 0.85, "neutral": 0.80,
}
_ASPECTS = {"16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1), "4:5": (4, 5)}


def _get_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    if explicit_key:
        return explicit_key
    return os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")


def normalize_clip_paths(clip_paths: list[Union[str, None]]) -> list[str]:
    """Filter to string paths."""
    return [p for p in clip_paths if isinstance(p, str)]


# ── MoviePy v1/v2 compatibility helpers ──────────────────────────────────────

def apply_fadein(clip, duration: float):
    if not duration or duration <= 0:
        return clip
    if hasattr(clip, "fadein"):
        return clip.fadein(duration)
    from moviepy import vfx
    return clip.with_effects([vfx.FadeIn(duration)])


def apply_fadeout(clip, duration: float):
    if not duration or duration <= 0:
        return clip
    if hasattr(clip, "fadeout"):
        return clip.fadeout(duration)
    from moviepy import vfx
    return clip.with_effects([vfx.FadeOut(duration)])


def apply_audio_fadein(aclip, duration: float):
    if aclip is None or not duration or duration <= 0:
        return aclip
    try:
        from moviepy import afx
        return aclip.with_effects([afx.AudioFadeIn(duration)])
    except Exception:
        return aclip


def apply_audio_fadeout(aclip, duration: float):
    if aclip is None or not duration or duration <= 0:
        return aclip
    try:
        from moviepy import afx
        return aclip.with_effects([afx.AudioFadeOut(duration)])
    except Exception:
        return aclip


def apply_end(clip, end_time: float):
    if end_time is None:
        return clip
    if hasattr(clip, "with_end"):
        return clip.with_end(end_time)
    if hasattr(clip, "set_end"):
        return clip.set_end(end_time)
    return clip


def apply_start(clip, t: float):
    return clip.with_start(t) if hasattr(clip, "with_start") else clip.set_start(t)


def apply_without_mask(clip):
    if clip is None:
        return clip
    if hasattr(clip, "without_mask"):
        return clip.without_mask()
    if hasattr(clip, "set_mask"):
        return clip.set_mask(None)
    try:
        clip.mask = None
    except Exception:
        pass
    return clip


def apply_cover_resize(clip, target_w: int, target_h: int,
                       focus: Optional[Tuple[float, float]] = None):
    """Scale to fill (target_w, target_h) without distortion, then crop.

    The crop window is centred on `focus` (frame-relative [x, y], e.g. the
    median detected face position) instead of the geometric centre, so a
    landscape interview reframed to 9:16 keeps the speaker in shot.
    """
    if clip is None:
        return clip
    w, h = clip.size
    if w == target_w and h == target_h:
        return clip
    scale = max(target_w / w, target_h / h)
    new_w, new_h = max(target_w, round(w * scale)), max(target_h, round(h * scale))
    resized = clip.resized((new_w, new_h)) if hasattr(clip, "resized") else clip.resize((new_w, new_h))
    fx, fy = focus if focus else (0.5, 0.5)
    x1 = int(max(0, min(new_w - target_w, fx * new_w - target_w / 2)))
    y1 = int(max(0, min(new_h - target_h, fy * new_h - target_h / 2)))
    if hasattr(resized, "cropped"):
        return resized.cropped(x1=x1, y1=y1, width=target_w, height=target_h)
    return resized.crop(x1=x1, y1=y1, width=target_w, height=target_h)


def apply_audio_volume(audio_clip, vol: float):
    if audio_clip is None:
        return None
    if hasattr(audio_clip, "with_volume_scaled"):
        return audio_clip.with_volume_scaled(vol)
    if hasattr(audio_clip, "volumex"):
        return audio_clip.volumex(vol)
    return audio_clip


def apply_audio_subclip(audio_clip, start_t: float, end_t: float):
    if audio_clip is None:
        return None
    if hasattr(audio_clip, "subclipped"):
        return audio_clip.subclipped(start_t, end_t)
    if hasattr(audio_clip, "subclip"):
        return audio_clip.subclip(start_t, end_t)
    return audio_clip


def apply_set_audio(video_clip, audio_clip):
    if video_clip is None:
        return None
    if hasattr(video_clip, "with_audio"):
        return video_clip.with_audio(audio_clip)
    if hasattr(video_clip, "set_audio"):
        return video_clip.set_audio(audio_clip)
    return video_clip


def apply_subclip(clip, start_t: float, end_t: float):
    start_t = max(0.0, float(start_t))
    end_t = max(start_t + 0.05, float(end_t))
    if hasattr(clip, "subclipped"):
        return clip.subclipped(start_t, end_t)
    if hasattr(clip, "subclip"):
        return clip.subclip(start_t, end_t)
    return clip


def _canvas_size(sizes: List[Tuple[int, int]], aspect: str, long_cap: int) -> Tuple[int, int]:
    """Output canvas. 'auto' = majority orientation's largest clip; otherwise
    the requested ratio. Long side capped at long_cap; dims kept even."""
    ratio = _ASPECTS.get((aspect or "auto").strip())
    if ratio:
        rw, rh = ratio
        if rw >= rh:
            w, h = long_cap, long_cap * rh / rw
        else:
            w, h = long_cap * rw / rh, long_cap
    else:
        landscape = [s for s in sizes if s[0] >= s[1]]
        portrait = [s for s in sizes if s[0] < s[1]]
        majority = landscape if len(landscape) >= len(portrait) else portrait
        bw, bh = max(majority, key=lambda s: s[0] * s[1])
        cap = min(1.0, long_cap / max(bw, bh))
        w, h = bw * cap, bh * cap
    return max(2, int(round(w / 2) * 2)), max(2, int(round(h / 2) * 2))


def _get_music_for_tone(tone: str) -> Optional[str]:
    tone = (tone or "").lower()
    if tone not in ("cinematic", "energetic", "sentimental", "epic", "calm"):
        return None
    return os.path.join(_MODULE_DIR, "assets", "music", f"{tone}.mp3")


def _normalize_audio_for_mix(input_path: str, start_sec: float, end_sec: Optional[float],
                             temp_files: list) -> Optional[str]:
    if not input_path or not os.path.exists(input_path):
        return None
    out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
    cmd = ["ffmpeg", "-y"]
    if start_sec and start_sec > 0.0:
        cmd += ["-ss", str(round(start_sec, 3))]
    cmd += ["-i", input_path]
    if end_sec is not None and end_sec > (start_sec or 0.0):
        cmd += ["-t", str(round(end_sec - (start_sec or 0.0), 3))]
    cmd += ["-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", out_path]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        temp_files.append(out_path)
        return out_path
    except Exception as e:
        print(f"⚠️ Audio normalization failed for {input_path}: {repr(e)}")
        try:
            os.remove(out_path)
        except Exception:
            pass
        return None


def _probe_duration(path: str) -> Optional[float]:
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True,
        )
        return float((r.stdout or "0").strip() or "0")
    except Exception:
        return None


def generate_video(
    clip_paths: List[str],
    storyline: str,
    transition_duration: float = 0.3,
    tone: str = "Cinematic",
    target_duration_sec: Optional[int] = None,
    mix_original_audio: bool = False,
    show_opening_card: bool = True,
    custom_music_path: Optional[str] = None,
    music_start_sec: float = 0.0,
    music_end_sec: Optional[float] = None,
    clip_metadata: Optional[Dict[str, Dict]] = None,  # keyed by path (legacy callers)
    plan_entries: Optional[List[Dict]] = None,        # ordered timeline entries (preferred)
    title_text: Optional[str] = None,                 # opening card text
    aspect: str = "auto",                             # auto | 16:9 | 9:16 | 1:1 | 4:5
    draft: bool = False,                              # fast low-res preview render
    report_out: Optional[Dict] = None,                # filled with the final timeline
) -> str:
    """Render the edit and return the output MP4 path.

    plan_entries (from scoring / the storyboard) is an ordered list of dicts,
    each with a `path` plus metadata: trim window, narrative role, emotion,
    arc weight/transition/slot, speech timestamps, face centre. The same path
    may appear more than once (several moments of one clip). Legacy callers
    can still pass clip_paths + a path-keyed clip_metadata dict.
    """
    from moviepy import (
        AudioFileClip,
        CompositeAudioClip,
        CompositeVideoClip,
        VideoFileClip,
        concatenate_audioclips,
        concatenate_videoclips,
    )

    temp_files: list = []
    tone_key = (tone or "cinematic").strip().lower()
    _fps, _trim_mult, _tdur_mult, _motion_w, _audio_w, _music_vol = \
        _TONE_PROFILES.get(tone_key, _TONE_PROFILES["cinematic"])
    ideal_transition = max(0.15, float(transition_duration)) * _tdur_mult
    desired_total = float(target_duration_sec) if target_duration_sec else 45.0

    # ── Plan → (path, meta) entries ──────────────────────────────────────────
    if plan_entries:
        entries = [(e["path"], dict(e)) for e in plan_entries if isinstance(e, dict) and e.get("path")]
    else:
        _meta = clip_metadata or {}
        entries = [(p, dict(_meta.get(p, {}))) for p in normalize_clip_paths(clip_paths)]

    # ── Music analysis (one pass) ────────────────────────────────────────────
    music_info = analyze_music(custom_music_path) if custom_music_path and os.path.exists(custom_music_path) else None
    _music_offset = float(music_start_sec or 0.0)

    def _energy_at_video_t(t: float) -> Optional[float]:
        if not music_info or len(music_info["curve"]) == 0:
            return None
        times, curve = music_info["times"], music_info["curve"]
        track_end = float(times[-1]) or 1.0
        mt = _music_offset + max(0.0, float(t))
        if mt > track_end:
            mt = mt % track_end
        idx = min(max(int(np.searchsorted(times, mt)), 0), len(curve) - 1)
        return float(curve[idx])

    # ── 4K proxies (one per unique source) ───────────────────────────────────
    proxy_for: Dict[str, str] = {}
    proxy_to_orig: Dict[str, str] = {}
    for p in dict.fromkeys(p for p, _ in entries):
        if _is_4k(p):
            px = _create_proxy(p)
            if px:
                proxy_for[p] = px
                proxy_to_orig[px] = p
                temp_files.append(px)
                print(f"[PROXY] 4K→1080p proxy created for {os.path.basename(p)}")
    has_4k = bool(proxy_to_orig) and not draft
    entries = [(proxy_for.get(p, p), m) for p, m in entries]

    # ── Load each unique source once ─────────────────────────────────────────
    load_errors: Dict[str, str] = {}

    def load_clip(path):
        for kwargs in ({}, {"audio": False}):
            try:
                clip = VideoFileClip(path, **kwargs)
                if not clip.duration or clip.duration < MIN_KEEP_SEC:
                    clip.close()
                    load_errors[path] = f"duration too short ({getattr(clip, 'duration', None)}s)"
                    return None
                if kwargs:
                    print(f"[load_clip] Loaded WITHOUT audio: {os.path.basename(path)}")
                return clip
            except Exception as exc:
                print(f"⚠️ [load_clip] load failed for {os.path.basename(path)} {kwargs}: {exc!r}")
                load_errors[path] = repr(exc)
        return None

    raws: Dict[str, object] = {}
    load_failures: List[str] = []
    for p in dict.fromkeys(p for p, _ in entries):
        r = load_clip(p)
        if r is None:
            load_failures.append(p)
        else:
            raws[p] = r

    # ── Canvas + face-guided reframing ───────────────────────────────────────
    focus_for: Dict[str, Tuple[float, float]] = {}
    for p, m in entries:
        fc = m.get("face_center")
        if p not in focus_for and isinstance(fc, (list, tuple)) and len(fc) == 2:
            focus_for[p] = (float(fc[0]), float(fc[1]))
    sizes = [tuple(r.size) for r in raws.values()]
    canvas = None
    if sizes:
        canvas = _canvas_size(sizes, aspect, 640 if draft else 1920)
        if any(s != canvas for s in sizes):
            print(f"[CANVAS] Normalizing clips to {canvas[0]}x{canvas[1]} "
                  f"(aspect={aspect}, mixed orientation/resolution or reframe requested)")
            raws = {p: apply_cover_resize(r, canvas[0], canvas[1], focus_for.get(p))
                    for p, r in raws.items()}

    # ── Expand multi-moment entries (fallback plans without the arc pass) ───
    expanded: List[Tuple[str, object, Dict]] = []
    for p, m in entries:
        raw = raws.get(p)
        if raw is None:
            continue
        segs = m.get("segments") or []
        if len(segs) >= 2:
            print(f"[SEGMENTS] {os.path.basename(p)} → {len(segs)} windows")
            for si, seg in enumerate(segs):
                if seg.get("start_sec") is None or seg.get("end_sec") is None:
                    continue
                s0, e0 = float(seg["start_sec"]), float(seg["end_sec"])
                expanded.append((p, raw, {
                    **m,
                    "trim_start_sec": s0, "trim_end_sec": e0,
                    "best_moment_sec": seg.get("best_moment_sec", (s0 + e0) / 2),
                    "narrative_role": seg.get("narrative_role", m.get("narrative_role", "development")),
                    "emotion": seg.get("emotion", m.get("emotion", "neutral")),
                    "shot_type": seg.get("shot_type", m.get("shot_type", "unknown")),
                    "visual_score": float(seg.get("visual_score", m.get("visual_score", 0.5))),
                    "description": seg.get("description", m.get("description", "")),
                    "segments": [],
                    "arc_transition": m.get("arc_transition") if si == 0 else None,
                }))
        else:
            expanded.append((p, raw, m))

    if not expanded:
        preview = "\n".join(f"  {fp}  →  {load_errors.get(fp, 'unknown')}" for fp in load_failures[:12])
        for f in temp_files:
            try:
                os.remove(f)
            except Exception:
                pass
        raise ValueError("No usable clips provided to generate_video().\n"
                         "Top load failures:\n" + (preview or "(no failure details)"))

    # ── Weights ──────────────────────────────────────────────────────────────
    story_kw = {t for t in re.findall(r"[a-zA-Z0-9']+", (storyline or "").lower())
                if len(t) >= 4}

    def _story_weight(m: Dict) -> float:
        desc = set(re.findall(r"[a-zA-Z0-9']+", str(m.get("description", "")).lower()))
        if not story_kw or not desc:
            return 0.0
        return min(1.0, len(desc & story_kw) / max(1, len(story_kw)))

    weights: List[float] = []
    for _, _, m in expanded:
        if m.get("arc_weight") is not None:
            weights.append(max(0.01, float(m["arc_weight"])))
            continue
        role = (m.get("narrative_role") or "development").lower()
        emo = (m.get("emotion") or "neutral").lower()
        vs = float(m.get("visual_score") or 0.5)
        weights.append(max(0.01, _ROLE_WEIGHT.get(role, 0.90)
                           * (0.35 + 0.65 * max(0.0, min(1.0, vs)))
                           * _EMOTION_WEIGHT.get(emo, 0.90)
                           * (1.0 + 0.25 * _story_weight(m))))

    keep = allocation.overflow_keep(weights, desired_total, FLOOR)
    if len(keep) < len(expanded):
        for i in range(len(expanded)):
            if i not in keep:
                print(f"[ALLOC] Budget overflow — dropping {os.path.basename(expanded[i][0])} "
                      f"(w={weights[i]:.2f})")
        expanded = [expanded[i] for i in keep]
        weights = [weights[i] for i in keep]

    # ── Transitions (decided BEFORE allocation: hard cuts consume no time) ───
    metas = [m for _, _, m in expanded]
    pair_types = pick_transitions(metas, tone_key)
    pair_ideal = [0.0 if t == "cut" else ideal_transition for t in pair_types]
    n_cuts = sum(1 for t in pair_types if t == "cut")
    print(f"[TRANSITIONS] {n_cuts}/{len(pair_types)} hard cuts; effects: "
          f"{[t for t in pair_types if t != 'cut']}")

    # ── Allocation ───────────────────────────────────────────────────────────
    clip_durs = [float(getattr(r, "duration", 0.0) or 0.0) for _, r, _ in expanded]
    alloc, ceilings, overlap_est = allocation.allocate(
        weights, clip_durs, desired_total, pair_ideal, _trim_mult, FLOOR)
    planned_total = sum(alloc)
    if planned_total < desired_total + overlap_est - 0.5:
        print(f"[DUR] ⚠️ Only {planned_total:.1f}s of usable footage for a {desired_total:.0f}s "
              f"target — delivering shorter instead of padding")

    n_entries = len(expanded)
    if n_entries > 1:
        if music_info:
            mults, cum = [], 0.0
            for a in alloc:
                e = _energy_at_video_t(cum + a / 2.0)
                mults.append(1.0 if e is None else (1.35 - 0.62 * e))
                cum += a
            print(f"[PACING] Music-energy pacing active (mult {min(mults):.2f}–{max(mults):.2f})")
        else:
            pat = _RHYTHM_PAT.get(tone_key, [1.0])
            mults = [pat[i % len(pat)] for i in range(n_entries)]
        alloc = allocation.modulate_pacing(alloc, ceilings, mults, FLOOR)

    print(f"[ALLOC] target={desired_total:.0f}s  entries={n_entries}")
    for (p, _, m), a, avail in zip(expanded, alloc, clip_durs):
        print(f"  {os.path.basename(p):<28} role={m.get('narrative_role', '?'):<11} "
              f"emotion={m.get('emotion', '?'):<10} alloc={a:.1f}s / {avail:.1f}s")

    # ── Trim (speech-safe) ───────────────────────────────────────────────────
    trim_log: Dict[int, Tuple[float, float]] = {}

    def _speech(i: int) -> Optional[Dict]:
        return expanded[i][2].get("speech")

    def _choose_window(clip, idx: int, alloc_sec: float, m: Dict) -> Tuple[float, float]:
        duration = float(getattr(clip, "duration", 0.0) or 0.0)
        target = min(duration, max(1.5, float(alloc_sec)))
        if duration <= target + 0.05:
            return 0.0, duration
        vts, vte = m.get("trim_start_sec"), m.get("trim_end_sec")
        if vts is not None and vte is not None:
            vts = max(0.0, min(duration, float(vts)))
            vte = max(0.0, min(duration, float(vte)))
            if vte - vts >= target * 0.5:
                if vte - vts > target:
                    center = (vts + vte) / 2.0
                    vts = max(0.0, center - target / 2.0)
                    vte = min(duration, vts + target)
                    vts = max(0.0, vte - target)
                elif vte - vts < target - 0.05:
                    extra = target - (vte - vts)
                    vts = max(0.0, vts - extra / 2.0)
                    vte = min(duration, vts + target)
                    vts = max(0.0, vte - target)
                return vts, vte
        bm = m.get("best_moment_sec")
        if bm is None:
            bm = m.get("emotional_peak_sec")
        if bm is not None:
            s0 = max(0.0, min(duration - target, float(bm) - target / 2.0))
            return s0, min(duration, s0 + target)
        best = _content_window_start(clip, duration, target, m)
        if best is not None:
            return best, min(duration, best + target)
        max_start = max(0.0, duration - target)
        if n_entries <= 1:
            s0 = max_start * 0.25
        elif idx == 0:
            s0 = max_start * 0.12
        elif idx == n_entries - 1:
            s0 = max_start * 0.72
        else:
            s0 = max_start * (0.22 + 0.46 * idx / max(1, n_entries - 1))
        return s0, min(duration, s0 + target)

    def _content_window_start(clip, duration: float, target: float, m: Dict) -> Optional[float]:
        max_start = max(0.0, duration - target)
        if max_start <= 0.01:
            return 0.0
        step = max(0.8, min(2.0, target / 3.0))
        offsets = np.linspace(0.0, max(0.05, target - 0.05), int(max(3, min(5, round(target * 0.8)))))
        best_score, best_start = -1.0, None
        for cand in np.arange(0.0, max_start + 1e-6, step):
            mv, av = [], []
            for off in offsets:
                t1 = min(duration - 0.06, float(cand + off))
                t2 = min(duration - 0.01, t1 + 0.05)
                if t2 <= t1:
                    continue
                try:
                    f1 = np.asarray(clip.get_frame(t1), dtype=np.float32)
                    f2 = np.asarray(clip.get_frame(t2), dtype=np.float32)
                    if f1.ndim == 3:
                        f1, f2 = f1.mean(axis=2), f2.mean(axis=2)
                    mv.append(float(np.mean(np.abs(f2 - f1)) / 255.0))
                except Exception:
                    pass
                try:
                    if getattr(clip, "audio", None) is not None:
                        av.append(float(np.mean(np.abs(np.asarray(clip.audio.get_frame(t1))))))
                except Exception:
                    pass
            if not mv and not av:
                continue
            center_bonus = 1.0 - abs((cand + target / 2) / max(0.001, duration) - 0.5)
            score = (_motion_w * (np.mean(mv) if mv else 0.0)
                     + _audio_w * (np.mean(av) if av else 0.0) + 0.08 * center_bonus)
            if score > best_score:
                best_score, best_start = score, float(cand)
        return best_start

    clips: list = []
    for i, ((p, raw, m), a) in enumerate(zip(expanded, alloc)):
        dur = float(raw.duration)
        s0, e0 = _choose_window(raw, i, a, m)
        s1, e1 = speech_mod.snap_window(s0, e0, m.get("speech"), dur, min_len=min(FLOOR, e0 - s0))
        if (s1, e1) != (s0, e0):
            print(f"[SPEECH] Entry {i}: window {s0:.2f}-{e0:.2f}s → {s1:.2f}-{e1:.2f}s (word-safe)")
        trim_log[i] = (s1, e1)
        clips.append(raw if (s1 <= 0.001 and e1 >= dur - 0.001)
                     else apply_without_mask(apply_subclip(raw, s1, e1)))
        gc.collect()

    def _recut(idx: int, new_start: float, new_end: float) -> None:
        clips[idx] = apply_without_mask(apply_subclip(expanded[idx][1], new_start, new_end))
        trim_log[idx] = (new_start, new_end)

    def _plan_tdurs() -> List[float]:
        tdurs, prev_d = [], float(clips[0].duration) if clips else 0.0
        for k in range(1, len(clips)):
            d_k = float(clips[k].duration)
            safe = min(pair_ideal[k - 1], 0.20 * min(prev_d, d_k))
            td = safe if safe >= 0.12 else 0.0
            tdurs.append(td)
            prev_d = d_k - td
        return tdurs

    def _boundary_time(k: int) -> float:
        """Timeline time of the cut between entry k and k+1."""
        tds = _plan_tdurs()
        t = 0.0
        for j in range(k + 1):
            t += float(clips[j].duration) - (tds[j] if j < len(tds) else 0.0)
        return t

    def _shift_boundary(k: int, delta: float, tag: str) -> bool:
        """Zero-sum move of cut k by delta: entry k's out-point +delta,
        entry k+1's out-point −delta. Total runtime and later cuts unchanged.
        Refuses moves that leave footage, go under FLOOR, or land mid-word."""
        s_k, e_k = trim_log[k]
        s_n, e_n = trim_log[k + 1]
        src_k = float(expanded[k][1].duration)
        src_n = float(expanded[k + 1][1].duration)
        new_e_k, new_e_n = e_k + delta, e_n - delta
        if not (s_k + FLOOR <= new_e_k <= src_k):
            return False
        if new_e_n - s_n < FLOOR or new_e_n > src_n:
            return False
        if speech_mod.is_mid_speech(new_e_k, _speech(k)) or speech_mod.is_mid_speech(new_e_n, _speech(k + 1)):
            return False
        _recut(k, s_k, new_e_k)
        _recut(k + 1, s_n, new_e_n)
        print(f"[{tag}] Cut {k + 1} moved {delta:+.2f}s")
        return True

    # ── Music alignment: climax on the drop, cuts on downbeats/beats ─────────
    locked_cuts: set = set()
    if music_info and len(clips) >= 2:
        total_len = sum(float(c.duration) for c in clips)
        to_video = lambda ts: [t - _music_offset for t in ts if 0 <= t - _music_offset < total_len]  # noqa: E731
        beats_v = to_video(music_info["beats"])
        downs_v = to_video(music_info["downbeats"])
        drops_v = to_video(music_info["drops"])
        climax = next((i for i, (_, _, m) in enumerate(expanded) if i > 0
                       and (m.get("arc_slot") or "").lower() == "climax"), None)
        if climax is not None and drops_v:
            k = climax - 1
            cut_t = _boundary_time(k)
            drop = min(drops_v, key=lambda d: abs(d - cut_t))
            if abs(drop - cut_t) <= 2.5 and _shift_boundary(k, drop - cut_t, "DROP"):
                locked_cuts.add(k)
                print(f"[DROP] Climax entry {climax} now starts on the music drop @ {drop:.2f}s")
        if len(beats_v) >= 2:
            intervals = sorted(b2 - b1 for b1, b2 in zip(beats_v, beats_v[1:]))
            med = intervals[len(intervals) // 2]
            max_beat_shift = min(0.45 * med, 0.8)
            max_down_shift = min(0.9 * med, 1.0)
            for k in range(len(clips) - 1):
                if k in locked_cuts:
                    continue
                cut_t = _boundary_time(k)
                target_t = None
                if downs_v:
                    nd = min(downs_v, key=lambda b: abs(b - cut_t))
                    if abs(nd - cut_t) <= max_down_shift:
                        target_t = nd
                if target_t is None:
                    nb = min(beats_v, key=lambda b: abs(b - cut_t))
                    if abs(nb - cut_t) <= max_beat_shift:
                        target_t = nb
                if target_t is None or abs(target_t - cut_t) < 0.02:
                    continue
                _shift_boundary(k, target_t - cut_t, "BEAT")

    # ── Residual correction: land on target before rendering ─────────────────
    if target_duration_sec and clips:
        for _ in range(3):
            expected = sum(float(c.duration) for c in clips) - sum(_plan_tdurs())
            residual = desired_total - expected
            if abs(residual) <= 0.15:
                break
            rooms = []
            for ri, c in enumerate(clips):
                s_i, e_i = trim_log[ri]
                src_d = float(expanded[ri][1].duration)
                rooms.append(max(0.0, src_d - e_i) if residual > 0 else max(0.0, (e_i - s_i) - FLOOR))
            total_room = sum(rooms)
            if total_room <= 1e-6:
                if residual > 0.5:
                    print(f"[DUR] ⚠️ No footage left to extend — ~{expected:.1f}s of {desired_total:.0f}s")
                break
            needed = min(abs(residual), total_room)
            for ri, room in enumerate(rooms):
                if room <= 0:
                    continue
                s_i, e_i = trim_log[ri]
                src_d = float(expanded[ri][1].duration)
                new_e = e_i + needed * room / total_room if residual > 0 else e_i - needed * room / total_room
                new_e = speech_mod.snap_point(new_e, _speech(ri), src_d, max_shift=0.6,
                                              lo=s_i + FLOOR, hi=src_d)
                _recut(ri, s_i, new_e)
    tdurs_plan = _plan_tdurs()

    # ── Assemble ─────────────────────────────────────────────────────────────
    transition_log: List[Dict] = []
    timeline: List[Dict] = []   # where each entry's source window lands
    first_fade = min(ideal_transition, 0.25 * clips[0].duration)
    first_fade = first_fade if first_fade >= 0.12 else 0.0
    final_clips = [apply_fadein(clips[0], first_fade)]
    eff = [float(c.duration) for c in clips]
    starts = [0.0]
    for i in range(1, len(clips)):
        prev, nxt = final_clips[-1], clips[i]
        ttype = pair_types[i - 1]
        tdur = tdurs_plan[i - 1] if i - 1 < len(tdurs_plan) else 0.0
        if ttype != "cut" and tdur > 0:
            try:
                transitioned = apply_transition(prev, nxt, ttype, tdur)
                final_clips[-1] = apply_without_mask(apply_end(transitioned, transitioned.duration))
                final_clips.append(apply_without_mask(apply_subclip(nxt, tdur, float(nxt.duration))))
                transition_log.append({"transition": ttype, "duration": tdur, "applied": True})
                starts.append(starts[-1] + eff[i - 1] - tdur)
                continue
            except Exception as e:
                print(f"⚠️ Transition failed ({ttype}) at clip {i}: {e!r} — using a hard cut")
            if float(nxt.duration) - tdur >= MIN_KEEP_SEC:
                s_i, e_i = trim_log[i]
                _recut(i, s_i, max(s_i + MIN_KEEP_SEC, e_i - tdur))
                nxt = clips[i]
                eff[i] = float(nxt.duration)
        transition_log.append({"transition": "cut", "duration": 0.0, "applied": False})
        final_clips.append(apply_without_mask(nxt))
        starts.append(starts[-1] + eff[i - 1])

    for i, (p, _, m) in enumerate(expanded):
        s_i, e_i = trim_log[i]
        timeline.append({
            "index": i,
            "entry_id": m.get("id"),
            "path": proxy_to_orig.get(p, p),
            "name": os.path.basename(proxy_to_orig.get(p, p)),
            "source_start": round(s_i, 3),
            "source_end": round(e_i, 3),
            "timeline_start": round(starts[i], 3),
            "timeline_end": round(starts[i] + (e_i - s_i), 3),
            "transition_in": transition_log[i - 1]["transition"] if i > 0 else None,
            "narrative_role": m.get("narrative_role"),
            "arc_slot": m.get("arc_slot"),
            "description": (m.get("description") or "")[:200],
        })

    same = all(getattr(c, "size", None) == getattr(final_clips[0], "size", None)
               and getattr(c, "fps", None) == getattr(final_clips[0], "fps", None) for c in final_clips)
    final = apply_without_mask(concatenate_videoclips(final_clips, method="chain" if same else "compose"))
    if target_duration_sec and float(final.duration or 0) > desired_total + 0.2:
        final = apply_subclip(final, 0.0, desired_total)

    # ── Opening title card ───────────────────────────────────────────────────
    # The same overlay is used here and in the 4K replay below, so it is drawn
    # at twice the size when a 4K version will be made from it.
    title_path, title_clip = None, None
    if show_opening_card:
        fw, fh = int(final.size[0]), int(final.size[1])
        k = 2 if has_4k else 1
        title_path = render_title((title_text or "").strip() or DEFAULT_TITLE, fw * k, fh * k,
                                  min(_fps, 24) if draft else _fps, float(final.duration or 0),
                                  animated=not draft)
        if title_path:
            temp_files.append(title_path)
            try:
                title_clip = VideoFileClip(title_path, has_mask=True, audio=False)
                layer = title_clip if k == 1 else (
                    title_clip.resized((fw, fh)) if hasattr(title_clip, "resized")
                    else title_clip.resize((fw, fh)))
                total = float(final.duration)
                final = apply_without_mask(CompositeVideoClip([final, layer], size=(fw, fh)))
                final = apply_end(final, total)
            except Exception as e:
                print(f"⚠️ [TITLE] Could not place the title: {e!r}")

    # ── Dialogue track with J/L-cuts ─────────────────────────────────────────
    music_path = None
    if custom_music_path and os.path.exists(custom_music_path):
        music_path = _normalize_audio_for_mix(custom_music_path, music_start_sec, music_end_sec,
                                              temp_files) or custom_music_path
    else:
        music_path = _get_music_for_tone(tone)
    has_music = bool(music_path and os.path.exists(music_path))
    original_audible = mix_original_audio or not has_music

    if original_audible and len(expanded) >= 2 and final.audio is not None:
        try:
            dialogue = _build_dialogue_track(expanded, trim_log, starts, eff, transition_log,
                                             float(final.duration), CompositeAudioClip)
            if dialogue is not None:
                final = apply_set_audio(final, dialogue)
        except Exception as e:
            print(f"⚠️ J/L-cut dialogue rebuild failed, keeping straight cuts: {e!r}")

    # ── Music + mix ──────────────────────────────────────────────────────────
    bg_music_clip = None
    if has_music:
        try:
            bg_music_clip = AudioFileClip(music_path)
            if bg_music_clip.duration < final.duration:
                loops = int(final.duration // max(0.1, bg_music_clip.duration)) + 1
                bg_music_clip = concatenate_audioclips([bg_music_clip] * max(1, loops))
            bg_music_clip = apply_audio_subclip(bg_music_clip, 0, min(bg_music_clip.duration, final.duration))
        except Exception as e:
            print(f"⚠️ Could not load background music from {music_path}: {e!r}")
            bg_music_clip = None
    elif music_path:
        print(f"⚠️ Background music file not found: {music_path} (see assets/music/README.md)")

    SOLO_MUSIC_VOL = 0.9
    try:
        if bg_music_clip and final.audio is not None and mix_original_audio:
            final = apply_set_audio(final, CompositeAudioClip([
                apply_audio_volume(final.audio, 1.0),
                apply_audio_volume(bg_music_clip, _music_vol),
            ]))
        elif bg_music_clip:
            final = apply_set_audio(final, apply_audio_volume(bg_music_clip, SOLO_MUSIC_VOL))
    except Exception as e:
        print(f"⚠️ Audio mix failed, keeping existing audio: {e!r}")

    if target_duration_sec and float(final.duration or 0) > desired_total + 0.02:
        final = apply_subclip(final, 0.0, desired_total)

    # ── Encode ───────────────────────────────────────────────────────────────
    temp_out = tempfile.NamedTemporaryFile(delete=False, suffix="_draft.mp4" if draft else ".mp4")
    temp_out.close()
    try:
        if draft:
            final.write_videofile(temp_out.name, codec="libx264", audio_codec="aac", fps=min(_fps, 24),
                                  threads=2, preset="ultrafast", ffmpeg_params=["-crf", "30"],
                                  logger=None)
        elif sys.platform == "darwin":
            try:
                final.write_videofile(temp_out.name, codec="h264_videotoolbox", audio_codec="aac",
                                      fps=_fps, threads=2)
            except Exception as hw_err:
                print(f"⚠️ Hardware encoding unavailable ({hw_err}), falling back to libx264...")
                final.write_videofile(temp_out.name, codec="libx264", audio_codec="aac",
                                      fps=_fps, threads=2, preset="medium")
        else:
            final.write_videofile(temp_out.name, codec="libx264", audio_codec="aac",
                                  fps=_fps, threads=2, preset="medium")
    finally:
        for c in [final, *clips, *raws.values()]:
            try:
                c.close()
            except Exception:
                pass
        if title_clip:
            try:
                title_clip.close()
            except Exception:
                pass
        if bg_music_clip:
            try:
                bg_music_clip.close()
            except Exception:
                pass
        for f in temp_files:
            if has_4k and (f in proxy_to_orig or f == title_path):
                continue  # still needed by the 4K replay below
            try:
                os.remove(f)
            except Exception:
                pass

    actual = _probe_duration(temp_out.name) if target_duration_sec else None
    if actual is not None:
        print(f"[DUR] output={actual:.2f}s  target={desired_total:.2f}s  delta={actual - desired_total:+.2f}s")

    out_path = temp_out.name
    if has_4k:
        print(f"[4K] Re-rendering {len(expanded)} segments at original resolution…")
        try:
            focus_idx = {i: focus_for[p] for i, (p, _, _) in enumerate(expanded) if p in focus_for}
            out_path = _ffmpeg_4k_render(
                expanded_entries=expanded, trim_log=trim_log, transition_log=transition_log,
                proxy_to_orig=proxy_to_orig, proxy_output_path=temp_out.name, target_fps=_fps,
                canvas_size=canvas, focus_by_index=focus_idx, title_path=title_path,
            )
            os.remove(temp_out.name)
        except Exception as e:
            print(f"⚠️ [4K] re-render failed, serving the 1080p render: {e!r}")
            out_path = temp_out.name
        finally:
            for px in [*proxy_to_orig, *([title_path] if title_path else [])]:
                try:
                    os.remove(px)
                except Exception:
                    pass

    if report_out is not None:
        report_out["timeline"] = timeline
        report_out["duration"] = actual
        report_out["transitions"] = [t["transition"] for t in transition_log]
        report_out["canvas"] = list(canvas) if canvas else None
    return out_path


def _build_dialogue_track(expanded, trim_log, starts, eff, transition_log, total_dur,
                          CompositeAudioClip):
    """Rebuild the original-audio track with J-cuts and L-cuts at hard cuts.

    Picture timing is untouched; each clip's audio is taken from its own
    source in sync with its picture, only extended past its picture edges:
      L-cut: outgoing audio continues `lag` s under the incoming picture
             (fading out) while the incoming audio fades in under it.
      J-cut: incoming audio starts `lead` s early under the outgoing
             picture (fading in) while the outgoing audio fades out.
    Returns None when no split edit applies (straight cuts are kept as-is).
    """
    n = len(expanded)
    lead = [0.0] * n
    lag = [0.0] * n
    applied = 0
    for i in range(1, n):
        if transition_log[i - 1]["transition"] != "cut":
            continue
        (_, raw_a, ma), (_, raw_b, mb) = expanded[i - 1], expanded[i]
        if getattr(raw_a, "audio", None) is None or getattr(raw_b, "audio", None) is None:
            continue
        kind, sec = speech_mod.plan_split_edit(
            ma.get("speech"), trim_log[i - 1][1], float(raw_a.duration),
            mb.get("speech"), trim_log[i][0],
        )
        if kind == "lag":
            lag[i - 1] = min(sec, max(0.0, eff[i] - 0.2))
        elif kind == "lead":
            lead[i] = min(sec, max(0.0, eff[i - 1] - 0.2))
        if kind != "none":
            applied += 1
            print(f"[J/L] Cut {i}: {'L-cut' if kind == 'lag' else 'J-cut'} {sec:.2f}s")
    if not applied:
        return None
    parts = []
    for i, (_, raw, _m) in enumerate(expanded):
        if getattr(raw, "audio", None) is None:
            continue
        s, _e = trim_log[i]
        src_dur = float(raw.duration)
        a_start = max(0.0, s - lead[i])
        a_end = min(src_dur, s + eff[i] + lag[i])
        if a_end - a_start < 0.05:
            continue
        a = apply_audio_subclip(raw.audio, a_start, a_end)
        fade_in = max(lead[i], lag[i - 1] if i > 0 else 0.0, 0.02)
        fade_out = max(lag[i], lead[i + 1] if i + 1 < n else 0.0, 0.02)
        a = apply_audio_fadeout(apply_audio_fadein(a, fade_in), fade_out)
        parts.append(apply_start(a, starts[i] - (s - a_start)))
    if not parts:
        return None
    track = CompositeAudioClip(parts)
    return track.with_duration(total_dur) if hasattr(track, "with_duration") else track.set_duration(total_dur)
