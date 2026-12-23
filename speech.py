# speech.py
"""Speech-aware cut helpers.

Whisper (or Gemini) gives us word and segment timestamps in SOURCE-clip time.
These pure functions use them to keep every cut out of the middle of a word,
prefer sentence ends, and decide where J-cuts / L-cuts make dialogue flow.

speech dict shape:
  {"segments": [{"start", "end", "text"}], "words": [{"start", "end", "word"}]}
Either list may be empty; everything degrades to a no-op without speech.
"""

from typing import Dict, List, Optional, Tuple

_SENTENCE_END = (".", "!", "?", "…")


def _words(speech: Optional[Dict]) -> List[Dict]:
    if not speech:
        return []
    out = []
    for w in speech.get("words") or []:
        try:
            s, e = float(w["start"]), float(w["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if e > s:
            out.append({"start": s, "end": e, "word": str(w.get("word", ""))})
    out.sort(key=lambda w: w["start"])
    return out


def _segments(speech: Optional[Dict]) -> List[Dict]:
    if not speech:
        return []
    out = []
    for g in speech.get("segments") or []:
        try:
            s, e = float(g["start"]), float(g["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if e > s:
            out.append({"start": s, "end": e, "text": str(g.get("text", "")).strip()})
    out.sort(key=lambda g: g["start"])
    return out


def has_speech(speech: Optional[Dict]) -> bool:
    return bool(_words(speech) or _segments(speech))


def is_mid_speech(t: float, speech: Optional[Dict], margin: float = 0.04) -> bool:
    """True when a cut at t would land inside a spoken word (or, with only
    segment timing available, inside a sentence)."""
    words = _words(speech)
    if words:
        return any(w["start"] + margin < t < w["end"] - margin for w in words)
    return any(g["start"] + 0.15 < t < g["end"] - 0.15 for g in _segments(speech))


def safe_cut_points(speech: Optional[Dict], duration: float) -> List[Tuple[float, int]]:
    """Candidate cut times with a quality grade.

    2 = sentence boundary / silence edge, 1 = pause between words (≥ 0.12 s).
    Clip start and end are always grade-2 candidates.
    """
    pts: List[Tuple[float, int]] = [(0.0, 2), (float(duration), 2)]
    words = _words(speech)
    segs = _segments(speech)
    sentence_ends = {round(g["end"], 2) for g in segs if g["text"].endswith(_SENTENCE_END)}
    if words:
        first, last = words[0], words[-1]
        pts.append((max(0.0, first["start"] - 0.06), 2))
        pts.append((min(duration, last["end"] + 0.06), 2))
        for a, b in zip(words, words[1:]):
            gap = b["start"] - a["end"]
            if gap >= 0.12:
                mid = (a["end"] + b["start"]) / 2.0
                grade = 2 if (gap >= 0.35 or round(a["end"], 2) in sentence_ends
                              or a["word"].strip().endswith(_SENTENCE_END)) else 1
                pts.append((mid, grade))
    else:
        for g in segs:
            pts.append((max(0.0, g["start"] - 0.05), 2 if g["text"] else 1))
            pts.append((min(duration, g["end"] + 0.05), 2 if g["text"].endswith(_SENTENCE_END) else 1))
    return sorted({(round(t, 3), q) for t, q in pts if 0.0 <= t <= duration})


def snap_point(t: float, speech: Optional[Dict], duration: float,
               max_shift: float = 1.2, lo: Optional[float] = None,
               hi: Optional[float] = None) -> float:
    """Move cut time t to the best nearby speech-safe point.

    Keeps t when it's already outside speech and no sentence boundary is
    within 0.3 s. Otherwise picks the candidate minimising
    |shift| − 0.25·grade inside [lo, hi] and ±max_shift. Returns t unchanged
    when nothing qualifies (never makes a cut worse than it was).
    """
    if not has_speech(speech):
        return t
    lo = 0.0 if lo is None else lo
    hi = float(duration) if hi is None else hi
    cands = [(p, q) for p, q in safe_cut_points(speech, duration)
             if lo - 1e-6 <= p <= hi + 1e-6 and abs(p - t) <= max_shift]
    mid = is_mid_speech(t, speech)
    if not mid:
        near_sentence = [p for p, q in cands if q == 2 and abs(p - t) <= 0.3]
        if not near_sentence:
            return t
        return min(near_sentence, key=lambda p: abs(p - t))
    if not cands:
        return t
    best = min(cands, key=lambda pq: abs(pq[0] - t) - 0.25 * pq[1])
    return float(best[0])


def snap_window(start: float, end: float, speech: Optional[Dict], src_duration: float,
                min_len: float = 1.5, max_shift: float = 1.2) -> Tuple[float, float]:
    """Snap a (start, end) trim window so neither edge splits a word.

    The in-point is snapped first and the window shifted with it (to preserve
    its length for the duration budget), then the out-point is snapped.
    """
    if not has_speech(speech) or end <= start:
        return start, end
    length = end - start
    new_s = snap_point(start, speech, src_duration, max_shift=max_shift,
                       lo=0.0, hi=max(0.0, src_duration - min_len))
    new_e = min(src_duration, new_s + length)
    new_e = snap_point(new_e, speech, src_duration, max_shift=max_shift,
                       lo=new_s + min_len, hi=src_duration)
    if new_e - new_s < min_len:
        return start, end
    return round(new_s, 3), round(new_e, 3)


def speech_overlaps(speech: Optional[Dict], a: float, b: float) -> bool:
    """Any speech inside source window [a, b]?"""
    words = _words(speech)
    if words:
        return any(w["end"] > a and w["start"] < b for w in words)
    return any(g["end"] > a and g["start"] < b for g in _segments(speech))


def first_speech_after(speech: Optional[Dict], t: float) -> Optional[float]:
    words = _words(speech)
    items = words if words else _segments(speech)
    starts = [w["start"] for w in items if w["start"] >= t - 1e-6]
    return min(starts) if starts else None


def last_speech_before(speech: Optional[Dict], t: float) -> Optional[float]:
    words = _words(speech)
    items = words if words else _segments(speech)
    ends = [w["end"] for w in items if w["end"] <= t + 1e-6]
    return max(ends) if ends else None


def plan_split_edit(prev_speech: Optional[Dict], prev_end: float, prev_src_dur: float,
                    next_speech: Optional[Dict], next_start: float,
                    max_offset: float = 0.6) -> Tuple[str, float]:
    """Decide whether a cut should become an L-cut or J-cut.

    Picture timing never changes; only the audio edit point moves, and every
    audio region stays in sync with its own source.

    L-cut ("lag"): the outgoing clip's speaker keeps talking just past the
      out-point (the phrase finishes within ~1.2 s) and the incoming clip is
      silent at its head — let that phrase finish under the new picture.
    J-cut ("lead"): the incoming clip has speech in the ~0.6 s BEFORE its
      in-point and the outgoing clip is quiet at its tail — pre-lap that
      speech under the old picture so the cut lands mid-thought.
    Returns ("lag" | "lead" | "none", seconds).
    """
    prev_items = _words(prev_speech) or _segments(prev_speech)
    next_items = _words(next_speech) or _segments(next_speech)

    next_quiet_head = not speech_overlaps(next_speech, next_start, next_start + 0.8)
    if prev_items and next_quiet_head:
        tail_room = max(0.0, prev_src_dur - prev_end)
        cont = [w for w in prev_items if w["start"] >= prev_end - 0.05]
        phrase_end = None
        cursor = prev_end
        for w in cont:
            if w["start"] - cursor > 0.2:
                break
            phrase_end = w["end"]
            cursor = w["end"]
        if phrase_end is not None and phrase_end - prev_end <= 1.2:
            lag = min(phrase_end - prev_end + 0.05, tail_room)
            if lag >= 0.15 and lag >= phrase_end - prev_end:
                return "lag", round(lag, 3)

    prev_quiet_tail = not speech_overlaps(prev_speech, prev_end - 0.8, prev_end)
    if next_items and prev_quiet_tail:
        window_lo = next_start - max_offset
        inside = [w for w in next_items
                  if w["start"] >= window_lo and w["end"] <= next_start + 0.05]
        straddle = [w for w in next_items if w["start"] < window_lo < w["end"]]
        if inside:
            earliest = min(w["start"] for w in inside)
            if straddle:
                # A word crosses the window edge — start after it instead.
                after = [w["start"] for w in inside if w["start"] >= max(x["end"] for x in straddle)]
                earliest = min(after) if after else None
            if earliest is not None:
                lead = min(next_start - earliest + 0.05, max_offset, next_start)
                if lead >= 0.15:
                    return "lead", round(lead, 3)
    return "none", 0.0
