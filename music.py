# music.py
"""Music analysis: beats, bars, energy envelope, drops, and best trim window.

One librosa pass per track (memoized in-process) feeds three consumers:
  * the editorial arc pass — so the climax clip is placed on the music's drop
    instead of at a fixed 60-75% of the sequence;
  * the editor's cut snapping — cuts prefer bar downbeats, then beats;
  * energy-adaptive pacing — short shots through loud passages, holds in lulls.
"""

import os
import threading
from typing import Dict, List, Optional

import numpy as np

_memo: Dict[tuple, dict] = {}
_memo_lock = threading.Lock()


def _estimate_downbeats(beats: np.ndarray, onset: np.ndarray, times: np.ndarray,
                        beats_per_bar: int = 4) -> List[float]:
    """Pick the bar phase whose beats carry the most onset energy.

    librosa has no downbeat tracker; in most popular music the downbeat is the
    strongest accent of the bar, so the phase (0..3) whose every-4th beat has
    the highest mean onset strength is a robust estimate.
    """
    if len(beats) < beats_per_bar * 2 or len(onset) == 0:
        return [float(b) for b in beats[::beats_per_bar]]
    idx = np.clip(np.searchsorted(times, beats), 0, len(onset) - 1)
    strength = onset[idx]
    best_phase, best_score = 0, -1.0
    for phase in range(beats_per_bar):
        s = float(np.mean(strength[phase::beats_per_bar]))
        if s > best_score:
            best_phase, best_score = phase, s
    return [float(b) for b in beats[best_phase::beats_per_bar]]


def _find_drops(curve: np.ndarray, times: np.ndarray, downbeats: List[float],
                frames_per_sec: float, max_drops: int = 3,
                min_separation_sec: float = 8.0) -> List[float]:
    """Moments where energy jumps sharply from a quieter passage.

    rise[i] = curve[i] − min(curve over the previous ~2 s). Peaks of rise that
    land in a loud region (curve ≥ 0.55) and jump by ≥ 0.25 are drops; each
    is snapped to the nearest downbeat within 0.6 s (drops land on the one).
    """
    if curve is None or len(curve) < 4:
        return []
    w = max(2, int(2.0 * frames_per_sec))
    n = len(curve)
    rise = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        lo = curve[max(0, i - w):i].min()
        rise[i] = curve[i] - lo
    cands = []
    for i in range(1, n - 1):
        if rise[i] >= 0.25 and curve[i] >= 0.55 and rise[i] >= rise[i - 1] and rise[i] >= rise[i + 1]:
            cands.append((float(rise[i]), float(times[i])))
    cands.sort(reverse=True)
    picked: List[float] = []
    for _, t in cands:
        if all(abs(t - p) >= min_separation_sec for p in picked):
            if downbeats:
                nd = min(downbeats, key=lambda b: abs(b - t))
                if abs(nd - t) <= 0.6:
                    t = nd
            picked.append(round(t, 3))
        if len(picked) >= max_drops:
            break
    return sorted(picked)


def analyze_music(audio_path: str) -> Optional[dict]:
    """Full analysis of a track. Returns None on failure.

    Keys: beats, downbeats (music-time seconds), times + curve (0-1 smoothed
    energy envelope: 60% RMS + 40% onset strength, ~1 s smoothing), tempo
    (BPM), duration, drops (music-time seconds).
    """
    if not audio_path or not os.path.exists(audio_path):
        return None
    try:
        st = os.stat(audio_path)
        key = (os.path.realpath(audio_path), st.st_size, int(st.st_mtime))
    except OSError:
        key = None
    if key is not None:
        with _memo_lock:
            if key in _memo:
                return _memo[key]
    try:
        import librosa  # type: ignore
        from scipy.ndimage import gaussian_filter1d

        y, sr = librosa.load(audio_path, sr=22050, mono=True)
        hop = 512
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time", hop_length=hop)
        tempo_f = float(np.atleast_1d(tempo)[0]) if np.size(tempo) else 0.0
        rms = librosa.feature.rms(y=y, hop_length=hop)[0]
        onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
        n = min(len(rms), len(onset))
        curve = (0.6 * (rms[:n] / (rms[:n].max() + 1e-9))
                 + 0.4 * (onset[:n] / (onset[:n].max() + 1e-9)))
        curve = gaussian_filter1d(curve, sigma=max(1, int(sr / hop)))
        cmin, cmax = float(curve.min()), float(curve.max())
        if cmax - cmin > 1e-6:
            curve = (curve - cmin) / (cmax - cmin)
        times = librosa.frames_to_time(np.arange(len(curve)), sr=sr, hop_length=hop)
        beats = np.asarray(beats, dtype=np.float64)
        downbeats = _estimate_downbeats(beats, onset[:n], times)
        drops = _find_drops(curve, times, downbeats, frames_per_sec=sr / hop)
        result = {
            "beats": [float(b) for b in beats],
            "downbeats": downbeats,
            "times": times,
            "curve": curve,
            "tempo": round(tempo_f, 2),
            "duration": float(len(y) / sr),
            "drops": drops,
        }
        if key is not None:
            with _memo_lock:
                _memo[key] = result
        return result
    except Exception as e:
        print(f"⚠️ Music analysis failed: {e!r}")
        return None


# ── Backwards-compatible helpers (formerly in editor.py) ─────────────────────

def detect_beats(audio_path: str) -> List[float]:
    a = analyze_music(audio_path)
    return list(a["beats"]) if a else []


def _music_energy_and_beats(audio_path: str):
    """(beat_times, envelope_times, envelope); ([], None, None) on failure."""
    a = analyze_music(audio_path)
    if not a:
        return [], None, None
    return list(a["beats"]), a["times"], a["curve"]


def music_structure(audio_path: str, start_sec: float = 0.0,
                    end_sec: Optional[float] = None,
                    target_duration_sec: float = 45.0) -> Optional[dict]:
    """Compact, edit-timeline view of the track for the editorial arc pass.

    All times are VIDEO-timeline seconds (music time − start_sec), clipped to
    the target duration. Returns None without usable music.
    """
    a = analyze_music(audio_path)
    if not a:
        return None
    start = float(start_sec or 0.0)
    target = float(target_duration_sec or 45.0)
    stop = start + target
    if end_sec is not None and float(end_sec) > start:
        stop = min(stop, float(end_sec))
    span = max(1.0, stop - start)
    times, curve = a["times"], a["curve"]

    bins = []
    for k in range(10):
        lo, hi = start + span * k / 10.0, start + span * (k + 1) / 10.0
        mask = (times >= lo) & (times < hi)
        bins.append(round(float(curve[mask].mean()), 2) if mask.any() else None)

    def _to_video(ts: List[float]) -> List[float]:
        return [round(t - start, 2) for t in ts if start <= t < stop]

    drops = _to_video(a["drops"])
    mask = (times >= start) & (times < stop)
    peak = None
    if mask.any():
        seg_t, seg_c = times[mask], curve[mask]
        peak = round(float(seg_t[int(np.argmax(seg_c))]) - start, 2)
    tempo = float(a.get("tempo") or 0.0)
    return {
        "tempo_bpm": round(tempo, 1) if tempo else None,
        "bar_sec": round(4 * 60.0 / tempo, 3) if tempo else None,
        "energy_by_10pct": bins,
        "drops_sec": drops,
        "peak_energy_sec": peak,
        "edit_span_sec": round(span, 2),
    }


def analyze_music_for_trim(audio_path: str, target_duration_sec: float = 45.0) -> dict:
    """Suggest the best trim window of a track for a target edit length.

    Finds the window of target_duration_sec with the highest mean energy, and
    nudges its start to the nearest preceding downbeat so the edit starts on
    the one. Returns { duration, suggested_start, suggested_end, energy_peaks,
    drops }.
    """
    a = analyze_music(audio_path)
    if not a:
        try:
            from app_utils import probe_duration_seconds
            dur = probe_duration_seconds(audio_path)
        except Exception:
            dur = 0.0
        return {
            "duration": round(dur, 2),
            "suggested_start": 0.0,
            "suggested_end": round(min(dur, target_duration_sec), 2),
            "energy_peaks": [],
            "drops": [],
        }
    total = float(a["duration"])
    if total <= target_duration_sec:
        return {
            "duration": round(total, 2),
            "suggested_start": 0.0,
            "suggested_end": round(total, 2),
            "energy_peaks": [],
            "drops": [round(d, 2) for d in a["drops"]],
        }
    times, curve = a["times"], a["curve"]
    fps = len(times) / max(1e-6, float(times[-1]) if len(times) else 1.0)
    window = min(int(target_duration_sec * fps), len(curve) - 1)
    csum = np.concatenate([[0.0], np.cumsum(curve)])
    means = (csum[window:] - csum[:-window]) / max(1, window)
    best = int(np.argmax(means)) if len(means) else 0
    start = float(times[min(best, len(times) - 1)])
    prev_down = [d for d in a["downbeats"] if d <= start + 1e-6 and start - d <= 2.5]
    if prev_down:
        start = max(prev_down)
    end = min(total, start + target_duration_sec)
    peak_frames = np.argsort(curve)[-5:][::-1].tolist()
    peaks = sorted(round(float(times[min(f, len(times) - 1)]), 2) for f in peak_frames)
    return {
        "duration": round(total, 2),
        "suggested_start": round(start, 2),
        "suggested_end": round(end, 2),
        "energy_peaks": peaks,
        "drops": [round(d, 2) for d in a["drops"]],
    }
