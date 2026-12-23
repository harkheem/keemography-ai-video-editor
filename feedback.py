# feedback.py
"""Learn clip-ranking preferences from what users actually keep.

The relevance score in scoring.py is a hand-weighted blend of ~10 signals.
Every time a user edits the storyboard (removes a clip, swaps one in from
the pool, renders what's left) or rates a finished video, we log each clip's
signal vector with a label:

  removed from the AI plan ............ 0  (weight 1.0)
  swapped / added in from the pool ...... 1  (weight 1.0)
  kept through to render ................ 1  (weight 0.3 — weak, it was the default)
  thumbs up / down on the final edit .... 1 / 0 for every clip in it (weight 0.5)

Once there are enough samples of both classes, a logistic regression over
those signals produces a probability that a user would keep a clip, which
scoring.py blends into the hand-tuned score as a bounded bonus. Until then
nothing changes. Stored as JSONL under the analysis cache dir
(FEEDBACK_PATH overrides).
"""

import json
import os
import threading
import time
from typing import Dict, List, Optional

import numpy as np

FEATURES = [
    "semantic_max", "semantic_mean", "lexical", "story_relevance", "visual_quality",
    "motion", "audio", "face", "text_quality", "has_transcript",
]
MIN_SAMPLES = int(os.getenv("FEEDBACK_MIN_SAMPLES", "40"))
MAX_BONUS = 0.15

_lock = threading.Lock()
_model_cache: Dict[str, object] = {"mtime": None, "model": None}


def feedback_path() -> str:
    p = os.getenv("FEEDBACK_PATH")
    if p:
        return p
    from cache import cache_dir
    return os.path.join(cache_dir(), "feedback.jsonl")


def feature_vector(features: Optional[Dict]) -> Optional[List[float]]:
    if not isinstance(features, dict):
        return None
    try:
        return [float(features.get(k) or 0.0) for k in FEATURES]
    except (TypeError, ValueError):
        return None


def record(items: List[Dict], label: int, weight: float, source: str) -> int:
    """Append labelled samples; items are clip dicts carrying 'features'."""
    rows = []
    for it in items:
        vec = feature_vector((it or {}).get("features"))
        if vec is None:
            continue
        rows.append({"x": vec, "y": int(bool(label)), "w": float(weight),
                     "src": source, "ts": round(time.time(), 1)})
    if not rows:
        return 0
    path = feedback_path()
    with _lock:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return len(rows)


def _load():
    path = feedback_path()
    X, y, w = [], [], []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if len(r.get("x") or []) != len(FEATURES):
                    continue
                X.append(r["x"])
                y.append(int(r["y"]))
                w.append(float(r.get("w", 1.0)))
    except OSError:
        pass
    return np.asarray(X, dtype=np.float32), np.asarray(y), np.asarray(w, dtype=np.float32)


def _fitted_model():
    path = feedback_path()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    with _lock:
        if _model_cache["mtime"] == mtime:
            return _model_cache["model"]
    X, y, w = _load()
    model = None
    if len(y) >= MIN_SAMPLES and 0 < int(y.sum()) < len(y):
        try:
            from sklearn.linear_model import LogisticRegression
            model = LogisticRegression(max_iter=500, C=1.0)
            model.fit(X, y, sample_weight=w)
            coefs = ", ".join(f"{k}={c:+.2f}" for k, c in zip(FEATURES, model.coef_[0]))
            print(f"[FEEDBACK] Learned preferences from {len(y)} samples: {coefs}")
        except Exception as e:
            print(f"⚠️ [FEEDBACK] fit failed: {e!r}")
            model = None
    with _lock:
        _model_cache["mtime"] = mtime
        _model_cache["model"] = model
    return model


def learned_bonus(feature_dicts: List[Dict]) -> Optional[np.ndarray]:
    """Per-clip score adjustment in [-MAX_BONUS, +MAX_BONUS], or None when
    there isn't enough feedback yet."""
    model = _fitted_model()
    if model is None or not feature_dicts:
        return None
    X = np.asarray([feature_vector(f) or [0.0] * len(FEATURES) for f in feature_dicts],
                   dtype=np.float32)
    try:
        p = model.predict_proba(X)[:, 1]
    except Exception:
        return None
    return ((p - 0.5) * 2.0 * MAX_BONUS).astype(np.float32)


def stats() -> Dict:
    X, y, _ = _load()
    return {"samples": int(len(y)), "positives": int(y.sum()) if len(y) else 0,
            "active": _fitted_model() is not None}
