from transition import list_available_transitions, pick_transitions


def _m(**kw):
    base = {"emotion": "neutral", "narrative_role": "development"}
    base.update(kw)
    return base


def test_cut_is_in_the_vocabulary():
    assert "cut" in list_available_transitions()


def test_default_is_hard_cut():
    picks = pick_transitions([_m(), _m(), _m(), _m()], "cinematic")
    assert picks == ["cut", "cut", "cut"]


def test_arc_choice_always_wins():
    picks = pick_transitions([_m(), _m(arc_transition="zoom_out")], "cinematic")
    assert picks == ["zoom_out"]


def test_resolution_dissolve_in_soft_tones_only():
    metas = [_m(emotion="tense"), _m(emotion="calm")]
    assert pick_transitions(metas, "sentimental") == ["crossfade"]
    assert pick_transitions(metas, "energetic") == ["cut"]


def test_effects_are_capped_and_never_repeat_back_to_back():
    metas = [_m(emotion="calm" if i % 2 == 0 else "tense") for i in range(12)]
    picks = pick_transitions(metas, "epic")
    effects = [p for p in picks if p != "cut"]
    assert len(effects) <= int(0.30 * len(picks) + 0.999)
    assert all(not (a != "cut" and a == b) for a, b in zip(picks, picks[1:]))


def test_deterministic():
    metas = [_m(emotion=e) for e in ["calm", "tense", "dramatic", "calm", "exciting"]]
    assert pick_transitions(metas, "epic") == pick_transitions(metas, "epic")
