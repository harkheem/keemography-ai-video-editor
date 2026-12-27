# title_card.py
"""Animated opening title, drawn frame by frame as a transparent video.

Each word rises into place one after another, the title holds, then fades out.
editor.py lays the result over the 1080p edit and render_4k.py lays it over the
4K one. Needs only Pillow, OpenCV and ffmpeg; the font is in assets/fonts.
"""

import os
import subprocess
import tempfile
import unicodedata
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TITLE_SEC = 3.0
MIN_TITLE_SEC = 1.0
FONT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "assets", "fonts", "Montserrat-Bold.ttf")

# Timing, in seconds
FIRST_WORD_AT = 0.15
WORD_GAP = 0.09         # delay between one word and the next
MAX_WORD_DELAY = 0.6    # long titles still finish arriving in time to be read
RISE_SEC = 0.6
FADE_OUT_SEC = 0.45

# Look, as a share of the font size
RISE = 0.45
LETTER_SPACING = 0.04
LINE_HEIGHT = 1.16
SHADOW_BLUR = 0.08
SHADOW_OPACITY = 0.6
COLUMN = 0.80           # text stays inside this share of the frame width


# ── Text layout ───────────────────────────────────────────────────────────────

def _load_font(size: int):
    # Basic layout everywhere, so titles look the same on every machine.
    return ImageFont.truetype(FONT_PATH, size, layout_engine=ImageFont.Layout.BASIC)


def _clean(text: str) -> str:
    """Tidy spacing and drop characters the font can't draw (emoji, etc.)."""
    text = unicodedata.normalize("NFC", " ".join((text or "").split()))
    font = _load_font(40)
    missing = bytes(font.getmask("\uffff"))
    return " ".join("".join(c for c in text if c == " " or bytes(font.getmask(c)) != missing).split())


def _word_width(word: str, font) -> float:
    letters = [c for c in word if not unicodedata.combining(c)]
    return sum(font.getlength(c) for c in letters) + LETTER_SPACING * font.size * max(0, len(letters) - 1)


def title_font_size(text: str, width: int, height: int) -> int:
    """Scaled to the frame, smaller for long titles, and small enough that the
    longest single word fits the column."""
    size = min(width, height) * (0.105 if len(text) <= 22 else 0.08)
    probe = _load_font(100)
    widest = max((_word_width(w, probe) for w in text.split()), default=1.0) / 100
    return max(12, int(min(size, width * COLUMN / max(widest, 0.01))))


def _wrap(widths: List[float], space: float, max_width: float) -> List[List[int]]:
    lines: List[List[int]] = []
    used = 0.0
    for i, w in enumerate(widths):
        if lines and used + space + w <= max_width:
            lines[-1].append(i)
            used += space + w
        else:
            lines.append([i])
            used = w
    return lines


def _balanced_lines(widths: List[float], space: float, max_width: float) -> List[List[int]]:
    """Wrap into as few lines as possible, then even out their lengths so no
    line is left with one stray word."""
    best = _wrap(widths, space, max_width)
    lo, hi = max(widths), max_width
    for _ in range(20):
        mid = (lo + hi) / 2
        trial = _wrap(widths, space, mid)
        if len(trial) <= len(best):
            best, hi = trial, mid
        else:
            lo = mid
    return best


def _draw_word(word: str, font, pad: int) -> np.ndarray:
    """The word as a 0-255 coverage mask, with *pad* empty pixels around it."""
    ascent, descent = font.getmetrics()
    img = Image.new("L", (int(np.ceil(_word_width(word, font))) + 2 * pad, ascent + descent + 2 * pad), 0)
    draw = ImageDraw.Draw(img)
    x, base = float(pad), ""
    base_x = x
    for c in word:
        if unicodedata.combining(c) and base:
            # Accents with no ready-made letter (as in Yoruba) are centred over
            # the letter by hand, and lifted when that letter is a capital.
            ink = font.getmask(c).getbbox()
            if ink:
                origin = font.getmask2(c, "L", anchor="ls")[1][0]
                lift = 0.18 * font.size if base.isupper() and unicodedata.combining(c) == 230 else 0
                centre = base_x + font.getlength(base) / 2
                draw.text((centre - origin - (ink[0] + ink[2]) / 2, pad + ascent - lift),
                          c, font=font, fill=255, anchor="ls")
            continue
        draw.text((x, pad + ascent), c, font=font, fill=255, anchor="ls")
        base, base_x = c, x
        x += font.getlength(c) + LETTER_SPACING * font.size
    return np.asarray(img)


# ── Animation ─────────────────────────────────────────────────────────────────

def _word_state(t: float, delay: float) -> Tuple[float, float]:
    """(opacity, how far below its resting place: 1 = start, 0 = arrived)."""
    p = min(1.0, max(0.0, (t - delay) / RISE_SEC))
    eased = 1.0 if p >= 1.0 else (1.0 - 2.0 ** (-10.0 * p)) / (1.0 - 2.0 ** -10.0)
    return eased, 1.0 - eased


def _title_opacity(t: float, duration: float) -> float:
    p = min(1.0, max(0.0, (t - (duration - FADE_OUT_SEC)) / FADE_OUT_SEC))
    return 1.0 - p * p


class _Title:
    """Lays the title out once, then draws any moment of it."""

    def __init__(self, text: str, width: int, height: int, duration: float):
        self.w, self.h, self.duration = width, height, duration
        size = title_font_size(text, width, height)
        font = _load_font(size)
        words = text.split()
        widths = [_word_width(w, font) for w in words]
        space = font.getlength(" ") + 2 * LETTER_SPACING * size
        lines = _balanced_lines(widths, space, width * COLUMN)
        ascent, descent = font.getmetrics()
        pad = max(2, int(size * SHADOW_BLUR * 4))
        self.rise = RISE * size
        top = (height - len(lines) * LINE_HEIGHT * size) / 2 + (LINE_HEIGHT * size - ascent - descent) / 2
        self.words = []
        for row, idxs in enumerate(lines):
            x = (width - sum(widths[i] for i in idxs) - space * (len(idxs) - 1)) / 2
            for i in idxs:
                letters = _draw_word(words[i], font, pad)
                shadow = cv2.GaussianBlur(letters, (0, 0), max(0.5, SHADOW_BLUR * size))
                delay = FIRST_WORD_AT + min(i * WORD_GAP, MAX_WORD_DELAY)
                self.words.append((letters, shadow, x - pad, top + row * LINE_HEIGHT * size - pad, delay))
                x += widths[i] + space
        self._last_key, self._last_frame = None, b""

    def frame(self, t: float) -> bytes:
        """RGBA pixels at *t* seconds."""
        states = [_word_state(t, d) for *_, d in self.words]
        fade = _title_opacity(t, self.duration)
        key = (tuple(states), fade)
        if key == self._last_key:       # nothing is moving
            return self._last_frame

        letters = np.zeros((self.h, self.w), np.uint8)
        shadow = np.zeros((self.h, self.w), np.uint8)
        for (word, blur, x, y, _), (opacity, below) in zip(self.words, states):
            if opacity <= 0:
                continue
            y = y + below * self.rise
            ix, iy = int(np.floor(x)), int(np.floor(y))
            # Sub-pixel shift keeps the last, slowest part of the rise smooth.
            shift = np.float32([[1, 0, x - ix], [0, 1, y - iy]])
            size = (word.shape[1] + 1, word.shape[0] + 1)
            x0, y0 = max(0, ix), max(0, iy)
            x1, y1 = min(self.w, ix + size[0]), min(self.h, iy + size[1])
            if x1 <= x0 or y1 <= y0:
                continue
            for layer, src, strength in ((letters, word, opacity), (shadow, blur, opacity * SHADOW_OPACITY)):
                moved = cv2.convertScaleAbs(cv2.warpAffine(src, shift, size), alpha=strength)
                area = layer[y0:y1, x0:x1]
                area[:] = cv2.max(area, moved[y0 - iy:y1 - iy, x0 - ix:x1 - ix])

        # White letters over a black shadow, as one straight-alpha image.
        under = cv2.multiply(shadow, cv2.bitwise_not(letters), scale=1 / 255)
        alpha = cv2.add(letters, under)
        grey = cv2.divide(letters, alpha, scale=255)
        if fade < 1.0:
            alpha = cv2.convertScaleAbs(alpha, alpha=fade)
        self._last_key = key
        self._last_frame = cv2.merge([grey, grey, grey, alpha]).tobytes()
        return self._last_frame


# ── Public entry point ────────────────────────────────────────────────────────

def render_title(text: str, width: int, height: int, fps: int, video_duration: float) -> Optional[str]:
    """Render *text* as a transparent .mov of width x height.

    Returns its path (the caller deletes it), or None when there is nothing to
    show or it could not be drawn. Never raises: a title must not fail an edit."""
    duration = min(TITLE_SEC, float(video_duration or 0))
    if duration < MIN_TITLE_SEC:
        return None
    out = None
    try:
        text = _clean(text)
        if not text:
            return None
        title = _Title(text, width, height, duration)
        fd, out = tempfile.mkstemp(suffix="_title.mov")
        os.close(fd)
        with tempfile.TemporaryFile() as log:
            proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                 "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                 "-c:v", "qtrle", "-pix_fmt", "argb", out],
                stdin=subprocess.PIPE, stderr=log)
            try:
                for i in range(int(round(duration * fps))):
                    proc.stdin.write(title.frame(i / fps))
                proc.stdin.close()
            except BrokenPipeError:
                pass                    # ffmpeg stopped early; its message is in the log
            except BaseException:
                proc.kill()
                proc.wait()
                raise
            if proc.wait() != 0:
                log.seek(0)
                raise RuntimeError(log.read().decode(errors="replace").strip()[-400:] or "ffmpeg failed")
        print(f"[TITLE] Rendered at {width}x{height}")
        return out
    except Exception as e:
        print(f"⚠️ [TITLE] Could not draw the title: {e!r}")
        if out and os.path.exists(out):
            os.remove(out)
        return None
