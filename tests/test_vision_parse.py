from scoring import _parse_vision_result, _vision_schema


def test_clamps_and_nulls():
    r = _parse_vision_result({
        "description": "a dog runs", "tags": ["Dog", "Beach"], "shot_type": "wide",
        "emotion": "happy", "visual_quality": 1.7, "best_moment_sec": 99,
        "emotional_peak_sec": -1, "trim_start_sec": 1.0, "trim_end_sec": 1.4,
        "moments": [
            {"start_sec": 6, "end_sec": 9, "shot_type": "close_up", "emotion": "happy",
             "visual_score": 0.8, "description": "b"},
            {"start_sec": 0, "end_sec": 3, "shot_type": "wide", "emotion": "calm",
             "visual_score": 0.6, "description": "a"},
            {"start_sec": 4, "end_sec": 4.5, "shot_type": "wide", "emotion": "calm",
             "visual_score": 0.9, "description": "too short"},
        ],
    }, clip_duration=10.0)
    assert r["visual_quality"] == 1.0
    assert r["best_moment_sec"] == 10.0
    assert r["emotional_peak_sec"] is None
    assert r["trim_start_sec"] is None  # window under 1 s rejected
    assert [m["description"] for m in r["moments"]] == ["a", "b"]  # timeline order, short dropped
    assert r["tags"] == ["dog", "beach"]


def test_schema_adds_speech_only_when_requested():
    assert "speech" not in _vision_schema(False)["properties"]
    assert "speech" in _vision_schema(True)["required"]
