from speech import is_mid_speech, plan_split_edit, snap_point, snap_window

# "Hello there. How are you" — sentence break between 1.0 and 1.6
SPEECH = {
    "segments": [
        {"start": 0.2, "end": 1.0, "text": "Hello there."},
        {"start": 1.6, "end": 2.8, "text": "How are you"},
    ],
    "words": [
        {"start": 0.2, "end": 0.55, "word": "Hello"},
        {"start": 0.6, "end": 1.0, "word": "there."},
        {"start": 1.6, "end": 1.9, "word": "How"},
        {"start": 1.95, "end": 2.2, "word": "are"},
        {"start": 2.25, "end": 2.8, "word": "you"},
    ],
}


def test_mid_word_detection():
    assert is_mid_speech(0.4, SPEECH)
    assert not is_mid_speech(1.3, SPEECH)      # in the sentence pause
    assert not is_mid_speech(0.4, None)         # no speech → never mid-speech


def test_snap_point_moves_cut_out_of_a_word_to_the_sentence_break():
    t = snap_point(0.85, SPEECH, duration=4.0, max_shift=1.0)
    assert not is_mid_speech(t, SPEECH)
    assert 1.0 <= t <= 1.6


def test_snap_point_leaves_safe_cut_alone_when_no_sentence_break_is_near():
    assert snap_point(3.5, SPEECH, duration=4.0) == 3.5


def test_snap_point_without_speech_is_identity():
    assert snap_point(1.234, {"segments": [], "words": []}, duration=4.0) == 1.234


def test_snap_window_keeps_both_edges_word_safe_and_min_length():
    s, e = snap_window(0.4, 2.0, SPEECH, src_duration=4.0, min_len=1.0)
    assert not is_mid_speech(s, SPEECH)
    assert not is_mid_speech(e, SPEECH)
    assert e - s >= 1.0


def test_l_cut_when_outgoing_phrase_runs_past_the_cut_and_incoming_head_is_quiet():
    quiet = {"segments": [], "words": []}
    kind, sec = plan_split_edit(SPEECH, prev_end=1.6, prev_src_dur=4.0,
                                next_speech=quiet, next_start=0.0)
    assert kind == "lag"
    assert sec >= 1.2 - 0.01 or sec > 0.15


def test_j_cut_when_incoming_speech_starts_just_before_its_in_point():
    quiet = {"segments": [], "words": []}
    kind, sec = plan_split_edit(quiet, prev_end=3.0, prev_src_dur=3.0,
                                next_speech=SPEECH, next_start=1.95)
    assert kind == "lead"
    assert 0.15 <= sec <= 0.6


def test_no_split_edit_without_speech():
    quiet = {"segments": [], "words": []}
    assert plan_split_edit(quiet, 2.0, 4.0, quiet, 0.0) == ("none", 0.0)
