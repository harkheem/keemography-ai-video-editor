# title_card.py
"""Opening title, rendered as a transparent video that is laid over the edit.

HyperFrames (titles/) draws the animated version. If it isn't installed or a
render fails, a plain still title is drawn with Pillow instead, so an edit
that asks for a title always gets one.
"""

import html
import os
import re
import shutil
import subprocess
import tempfile
from typing import List, Optional

TITLE_SEC = 3.0
MIN_TITLE_SEC = 1.0

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "titles")
_CLI = os.path.join(_DIR, "node_modules", "hyperframes", "bin", "hyperframes.mjs")
_MIN_NODE = (22, 19)
_TIMEOUT_SEC = 240


def title_font_size(text: str, width: int, height: int) -> int:
    """Pixels: scaled to the frame, smaller for long titles, and small enough
    that the longest single word fits inside the 80% text column."""
    size = min(width, height) * (0.105 if len(text) <= 22 else 0.08)
    longest = max((len(w) for w in text.split()), default=1)
    return max(12, int(min(size, width * 0.80 / (longest * 0.86))))


def _find_node() -> Optional[str]:
    """A Node new enough for HyperFrames, or None."""
    for node in (shutil.which("node"), "/opt/homebrew/bin/node", "/usr/local/bin/node"):
        if not node or not os.path.exists(node):
            continue
        try:
            out = subprocess.run([node, "-v"], capture_output=True, text=True, timeout=15).stdout
            major, minor = re.match(r"v(\d+)\.(\d+)", out).groups()
            if (int(major), int(minor)) >= _MIN_NODE:
                return node
        except Exception:
            continue
    return None


def _build_html(text: str, width: int, height: int, fps: int, duration: float) -> str:
    words = " ".join(
        f'<span class="word" style="animation-delay:{0.15 + min(i * 0.09, 0.6):.2f}s">{html.escape(w)}</span>'
        for i, w in enumerate(text.split())
    )
    values = {
        "WIDTH": width, "HEIGHT": height, "FPS": fps, "DURATION": f"{duration:.3f}",
        "LEAVE": f"{duration - 0.5:.3f}", "FONT_SIZE": title_font_size(text, width, height),
        "WORDS": words,
    }
    with open(os.path.join(_DIR, "template", "index.html"), encoding="utf-8") as f:
        page = f.read()
    # One pass, so a title that happens to contain {{...}} is left alone.
    return re.sub(r"\{\{(\w+)\}\}", lambda m: str(values[m.group(1)]), page)


def _render_hyperframes(text, width, height, fps, duration, out_path) -> None:
    if not os.path.exists(_CLI):
        raise RuntimeError("HyperFrames is not installed (run: cd titles && npm install)")
    node = _find_node()
    if not node:
        raise RuntimeError(f"Node {_MIN_NODE[0]}.{_MIN_NODE[1]} or newer not found")
    env = {**os.environ, "HYPERFRAMES_NO_TELEMETRY": "1", "HYPERFRAMES_NO_UPDATE_CHECK": "1"}
    env["PATH"] = os.path.dirname(node) + os.pathsep + env.get("PATH", "")
    with tempfile.TemporaryDirectory(prefix="keemo_title_") as project:
        with open(os.path.join(project, "index.html"), "w", encoding="utf-8") as f:
            f.write(_build_html(text, width, height, fps, duration))
        res = subprocess.run(
            [node, _CLI, "render", project, "--format", "mov", "--fps", str(fps),
             "--output", out_path, "--quiet"],
            capture_output=True, text=True, timeout=_TIMEOUT_SEC, env=env, cwd=project,
        )
    if res.returncode != 0:
        raise RuntimeError((res.stderr or res.stdout or "render failed").strip()[-400:])


def _wrap(draw, text: str, font, max_width: float) -> str:
    lines: List[str] = []
    for word in text.split():
        trial = f"{lines[-1]} {word}" if lines else word
        if lines and draw.textlength(trial, font=font) <= max_width:
            lines[-1] = trial
        else:
            lines.append(word)
    return "\n".join(lines)


def _render_plain(text, width, height, fps, duration, out_path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(title_font_size(text, width, height))   # ships with Pillow
    draw.multiline_text((width / 2, height / 2), _wrap(draw, text, font, width * 0.8),
                        font=font, fill="white", anchor="mm", align="center",
                        stroke_width=max(1, height // 540), stroke_fill=(0, 0, 0, 150))
    png = out_path + ".png"
    img.save(png)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loop", "1", "-framerate", str(fps), "-i", png, "-t", f"{duration:.3f}",
             "-vf", f"format=rgba,fade=t=in:st=0:d=0.4:alpha=1,fade=t=out:st={duration - 0.4:.3f}:d=0.4:alpha=1",
             "-c:v", "qtrle", "-pix_fmt", "argb", out_path],
            check=True, capture_output=True, text=True,
        )
    finally:
        os.remove(png)


def render_title(text: str, width: int, height: int, fps: int, video_duration: float,
                 animated: bool = True) -> Optional[str]:
    """Render *text* as a transparent .mov of width x height.

    Returns its path (the caller deletes it), or None when there is nothing to
    show or no renderer worked. Never raises: a title must not fail an edit."""
    text = " ".join((text or "").split())
    duration = min(TITLE_SEC, float(video_duration or 0))
    if not text or duration < MIN_TITLE_SEC:
        return None
    renderers = ([_render_hyperframes] if animated else []) + [_render_plain]
    for render in renderers:
        fd, out = tempfile.mkstemp(suffix="_title.mov")
        os.close(fd)
        try:
            render(text, width, height, fps, duration, out)
            if os.path.getsize(out) > 0:
                print(f"[TITLE] {'HyperFrames' if render is _render_hyperframes else 'Plain'} "
                      f"title rendered at {width}x{height}")
                return out
            raise RuntimeError("renderer produced an empty file")
        except Exception as e:
            print(f"⚠️ [TITLE] {render.__name__.strip('_')} failed: {e}")
        if os.path.exists(out):
            os.remove(out)
    return None
