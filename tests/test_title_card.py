import os
import subprocess

import numpy as np
import pytest

import title_card
from editor import generate_video
from media_probe import probe_size


def _white_share(video, at_sec):
    """Share of near-white pixels in one frame."""
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-ss", str(at_sec), "-i", video, "-frames:v", "1",
         "-vf", "scale=640:-2", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True).stdout
    return float((np.frombuffer(raw, np.uint8) > 200).mean())


@pytest.fixture
def dark_clip(tmp_path, require_ffmpeg):
    def _make(name, width, height):
        out = str(tmp_path / name)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "lavfi", "-i", f"color=c=0x304050:s={width}x{height}:d=3:r=24",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
             "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-pix_fmt", "yuv420p", out],
            check=True)
        return out
    return _make


def test_title_text_is_escaped_and_not_treated_as_a_template():
    page = title_card._build_html("Tolu & <b>Ade</b> {{WIDTH}}", 1920, 1080, 24, 3.0)
    assert "&amp;" in page and "&lt;b&gt;Ade&lt;/b&gt;" in page
    assert ">{{WIDTH}}</span>" in page


def test_long_words_shrink_to_fit():
    assert title_card.title_font_size("SUPERCALIFRAGILISTIC", 1080, 1920) < \
        title_card.title_font_size("LAGOS", 1080, 1920)


def test_no_title_for_blank_text_or_very_short_videos():
    assert title_card.render_title("   ", 640, 360, 24, 5) is None
    assert title_card.render_title("Hi", 640, 360, 24, 0.5) is None


@pytest.mark.integration
@pytest.mark.parametrize("size", [(1920, 1080), (3840, 2160)], ids=["1080p", "4k"])
@pytest.mark.parametrize("animated", [True, False], ids=["hyperframes", "plain-fallback"])
def test_title_shows_then_leaves(dark_clip, monkeypatch, capsys, size, animated):
    if animated and not (os.path.exists(title_card._CLI) and title_card._find_node()):
        pytest.skip("HyperFrames not installed (cd titles && npm ci)")
    if not animated:
        monkeypatch.setattr(title_card, "_CLI", "/nonexistent")
    a, b = dark_clip("a.mp4", *size), dark_clip("b.mp4", *size)
    out = generate_video([a, b], "title", tone="Cinematic", target_duration_sec=5,
                         show_opening_card=True, title_text="ONE NIGHT IN LAGOS")
    try:
        assert ("HyperFrames title" if animated else "Plain title") in capsys.readouterr().out
        assert probe_size(out) == size
        assert _white_share(out, 1.5) > 0.004     # title is up
        assert _white_share(out, 3.6) == 0.0      # and gone again
    finally:
        os.remove(out)


@pytest.mark.integration
def test_title_can_be_turned_off(dark_clip):
    a = dark_clip("a.mp4", 1280, 720)
    out = generate_video([a], "none", target_duration_sec=3, show_opening_card=False, title_text="NOPE")
    try:
        assert _white_share(out, 1.5) == 0.0
    finally:
        os.remove(out)
