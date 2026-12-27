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


def test_every_word_fits_the_column():
    for text in ("SUPERCALIFRAGILISTICEXPIALIDOCIOUS", "One Night In Lagos With Friends", "HI"):
        size = title_card.title_font_size(text, 1080, 1920)
        font = title_card._load_font(size)
        assert max(title_card._word_width(w, font) for w in text.split()) <= 1080 * title_card.COLUMN + 2


def test_lines_are_balanced():
    lines = title_card._balanced_lines([40, 40, 40, 40], 5, 140)
    assert lines == [[0, 1], [2, 3]]          # not three words and a stray


def test_emoji_dropped_and_yoruba_accents_kept():
    assert title_card._clean("  Lagos \U0001F389  night ") == "Lagos night"
    word = title_card._clean("\u1ecdj\u1ecd\u0301")
    assert "\u0301" in word
    font = title_card._load_font(80)
    with_accent = title_card._draw_word(word, font, 10)
    without = title_card._draw_word(word.replace("\u0301", ""), font, 10)
    assert with_accent.astype(int).sum() > without.astype(int).sum()


def test_no_title_for_blank_text_or_very_short_videos():
    assert title_card.render_title("   ", 640, 360, 24, 5) is None
    assert title_card.render_title("Hi", 640, 360, 24, 0.5) is None


@pytest.mark.integration
@pytest.mark.parametrize("size", [(1920, 1080), (3840, 2160)], ids=["1080p", "4k"])
def test_title_shows_then_leaves(dark_clip, size):
    a, b = dark_clip("a.mp4", *size), dark_clip("b.mp4", *size)
    out = generate_video([a, b], "title", tone="Cinematic", target_duration_sec=5,
                         show_opening_card=True, title_text="ONE NIGHT IN LAGOS")
    try:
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
