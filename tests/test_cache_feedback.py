import numpy as np


def test_fingerprint_and_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYSIS_CACHE_DIR", str(tmp_path / "cache"))
    import cache
    f = tmp_path / "clip.bin"
    f.write_bytes(b"x" * 1000)
    fp1 = cache.fingerprint(str(f))
    copy = tmp_path / "copy.bin"
    copy.write_bytes(b"x" * 1000)
    assert fp1 and fp1 == cache.fingerprint(str(copy))  # same bytes, new path → same key
    key = cache.clip_key(str(f), "v1")
    assert cache.get("ns", key) is None
    cache.put("ns", key, {"a": 1})
    assert cache.get("ns", key) == {"a": 1}
    monkeypatch.setenv("ANALYSIS_CACHE", "0")
    assert cache.get("ns", key) is None


def test_feedback_inactive_until_enough_samples_then_learns(tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBACK_PATH", str(tmp_path / "fb.jsonl"))
    import feedback
    feats_good = {k: 0.0 for k in feedback.FEATURES}
    feats_good["visual_quality"] = 0.9
    feats_bad = {k: 0.0 for k in feedback.FEATURES}
    feats_bad["visual_quality"] = 0.1
    assert feedback.learned_bonus([feats_good]) is None
    for _ in range(30):
        feedback.record([{"features": feats_good}], 1, 1.0, "test")
        feedback.record([{"features": feats_bad}], 0, 1.0, "test")
    bonus = feedback.learned_bonus([feats_good, feats_bad])
    assert bonus is not None
    assert bonus[0] > 0 > bonus[1]
    assert np.all(np.abs(bonus) <= feedback.MAX_BONUS + 1e-6)
