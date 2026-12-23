import subprocess

import pytest


@pytest.fixture
def drop_track(tmp_path, require_ffmpeg):
    """8 s of quiet clicks at 120 BPM, then 8 s of loud clicks — one clear drop at ~8 s."""
    out = str(tmp_path / "drop.wav")
    flt = ("aevalsrc='(if(lt(mod(t,0.5),0.03),1,0))*sin(2*PI*880*t)*if(lt(t,8),0.08,0.9)'"
           ":s=22050:d=16")
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", flt, "-loglevel", "error", out], check=True)
    return out


def test_beats_downbeats_and_drop(drop_track):
    from music import analyze_music
    a = analyze_music(drop_track)
    assert a is not None
    assert len(a["beats"]) > 8
    assert set(a["downbeats"]).issubset(set(a["beats"]))
    assert any(6.0 <= d <= 10.0 for d in a["drops"])


def test_structure_is_in_video_time(drop_track):
    from music import music_structure
    s = music_structure(drop_track, start_sec=4.0, target_duration_sec=10.0)
    assert len(s["energy_by_10pct"]) == 10
    assert any(2.0 <= d <= 6.0 for d in s["drops_sec"])  # drop @~8 s music → ~4 s video
    assert s["energy_by_10pct"][-1] > s["energy_by_10pct"][0]


def test_trim_suggestion_prefers_loud_section(drop_track):
    from music import analyze_music_for_trim
    r = analyze_music_for_trim(drop_track, target_duration_sec=6.0)
    assert r["suggested_start"] >= 6.0
