# render_4k.py
"""4K proxy workflow.

MoviePy edits 1080p proxies of any 4K source (≈4× less data per frame);
afterwards ffmpeg replays the exact trim windows + transitions on the
original 4K files and muxes in the proxy render's finished audio track.
"""

import os
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple


# ── 4K proxy helpers ──────────────────────────────────────────────────────────

def _probe_resolution(path: str) -> tuple:
    """Returns (width, height) of the first video stream; (0, 0) on failure."""
    if not path or not os.path.exists(path):
        return (0, 0)
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=s=x:p=0",
        path,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        parts = (res.stdout or "").strip().split("x")
        if len(parts) == 2:
            return (int(parts[0]), int(parts[1]))
    except Exception:
        pass
    return (0, 0)


def _is_4k(path: str) -> bool:
    """True when clip resolution is 4K or higher (≥ 3840 wide or ≥ 2160 tall)."""
    w, h = _probe_resolution(path)
    return w >= 3840 or h >= 2160


def _create_proxy(src_path: str, height: int = 1080) -> Optional[str]:
    """
    Downscale *src_path* to *height* lines for fast MoviePy processing.
    Tries VideoToolbox (Apple GPU) first, falls back to libx264 ultrafast.
    Returns a temp .mp4 path, or None on failure.
    """
    proxy = tempfile.NamedTemporaryFile(delete=False, suffix="_proxy.mp4")
    proxy_path = proxy.name
    proxy.close()

    def _try(cmd):
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            return os.path.exists(proxy_path) and os.path.getsize(proxy_path) > 4096
        except subprocess.CalledProcessError:
            return False

    scale_filter = f"scale=-2:{height}:flags=lanczos"
    # Picture and sound only: cameras add timecode and other data tracks.
    tracks = ["-map", "0:v:0", "-map", "0:a:0?", "-dn", "-write_tmcd", "0"]

    if _try(["ffmpeg", "-y", "-hwaccel", "videotoolbox", "-i", src_path,
             *tracks, "-vf", scale_filter, "-c:v", "h264_videotoolbox", "-b:v", "8M",
             "-c:a", "aac", "-b:a", "192k", proxy_path]):
        return proxy_path

    if _try(["ffmpeg", "-y", "-i", src_path,
             *tracks, "-vf", scale_filter, "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
             "-c:a", "aac", "-b:a", "192k", proxy_path]):
        return proxy_path

    try:
        os.remove(proxy_path)
    except Exception:
        pass
    return None


def _ffmpeg_4k_render(
    expanded_entries: list,   # list of (path, raw, meta) — path may be proxy
    trim_log: dict,           # {expanded_index: (start_sec, end_sec)} on raw/proxy
    transition_log: list,     # [{transition, duration, applied}] len = n_clips-1
    proxy_to_orig: dict,      # proxy_path → original_4k_path
    proxy_output_path: str,   # the proxy MP4 (its audio is muxed into 4K output)
    target_fps: int,
    canvas_size: Optional[Tuple[int, int]] = None,   # proxy canvas (w, h) — sets output aspect
    focus_by_index: Optional[Dict[int, Tuple[float, float]]] = None,  # face-guided crop centres
    title_path: Optional[str] = None,   # transparent opening title, laid over the start
) -> str:
    """
    Re-render the final edit at the original 4K resolution using ffmpeg.

    1. Each clip is trimmed to exactly the window chosen during proxy editing
       (recorded in trim_log), but applied to the ORIGINAL 4K source file.
    2. All segments are scaled to a uniform resolution (that of the first 4K clip).
    3. xfade / concat transitions matching the proxy edit are applied.
    4. The opening title, if any, is laid over the result.
    5. The audio track from the proxy output (perfectly mixed by MoviePy) is muxed
       in — so music, original-audio blending, etc. are all preserved.

    Falls back: caller catches RuntimeError and serves the proxy output instead.
    """
    _XFADE_MAP = {
        "crossfade":   "fade",
        "fadein":      "fadeblack",
        "fadeout":     "fadeblack",
        "slide_left":  "slideleft",
        "slide_right": "slideright",
        "slide_up":    "slideup",
        "slide_down":  "slidedown",
        "zoom_in":     "zoomin",
        "zoom_out":    "fadeblack",
    }

    n = len(expanded_entries)
    if n == 0:
        raise ValueError("No clips to render")

    # ── Build (orig_path, start_sec, end_sec) per segment ────────────────────
    segments = []
    for i, (path, raw, _m) in enumerate(expanded_entries):
        orig = proxy_to_orig.get(path, path)
        d = float(getattr(raw, "duration", 0.0) or 0.0)
        s, e = trim_log.get(i, (0.0, d))
        s = max(0.0, float(s))
        e = max(s + 0.1, float(e))
        segments.append((orig, s, e))

    # ── Determine output resolution ───────────────────────────────────────────
    out_w, out_h = 0, 0
    for orig, _s, _e in segments:
        if orig in proxy_to_orig.values():
            w, h = _probe_resolution(orig)
            if w > 0 and h > 0:
                out_w, out_h = w, h
                break
    if out_w == 0:
        out_w, out_h = 3840, 2160
    # Match the proxy edit's canvas aspect (auto majority orientation, or the
    # user's 16:9 / 9:16 / 1:1 choice) at the 4K source's long-side resolution.
    if canvas_size and canvas_size[0] > 0 and canvas_size[1] > 0:
        long_side = max(out_w, out_h)
        cw, ch = canvas_size
        out_w = int(round(long_side * cw / max(cw, ch) / 2) * 2)
        out_h = int(round(long_side * ch / max(cw, ch) / 2) * 2)

    # ── ffmpeg inputs ─────────────────────────────────────────────────────────
    # Software decode only — hardware decode (videotoolbox) bypasses software
    # filter timebase normalization, causing xfade to see 1/1000000 vs 1/fps
    # mismatches on chained transitions. Hardware encode is still used below.
    cmd = ["ffmpeg", "-y"]
    for orig, _s, _e in segments:
        cmd += ["-i", orig]

    # ── filter_complex: trim + normalize each clip ────────────────────────────
    filter_parts = []
    clip_durs = []
    for i, (_orig, s, e) in enumerate(segments):
        d = e - s
        clip_durs.append(d)
        # Cover-crop (scale to fill + center-crop) rather than a plain
        # scale=W:H — sources can mix portrait/landscape and other aspect
        # ratios, and forcing an exact W:H would stretch/distort those.
        fx, fy = (focus_by_index or {}).get(i, (0.5, 0.5))
        crop_x = f"'max(0,min(iw-ow,{fx:.4f}*iw-ow/2))'"
        crop_y = f"'max(0,min(ih-oh,{fy:.4f}*ih-oh/2))'"
        filter_parts.append(
            f"[{i}:v]trim=start={s:.4f}:end={e:.4f},"
            f"setpts=PTS-STARTPTS,"
            f"fps={target_fps},"
            f"settb=1/{target_fps},"
            f"scale={out_w}:{out_h}:flags=lanczos:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h}:{crop_x}:{crop_y},setsar=1,"
            f"format=yuv420p[v{i}]"
        )

    fc = ";".join(filter_parts)

    prev_label = "v0"
    if n > 1:
        cum_dur = clip_durs[0]
        for i in range(1, n):
            tlog = transition_log[i - 1] if i - 1 < len(transition_log) else {}
            tdur = float(tlog.get("duration", 0.0))
            ttype = tlog.get("transition", "crossfade")
            applied = bool(tlog.get("applied", False))
            xftype = _XFADE_MAP.get(ttype, "fade")
            out_label = f"xv{i}"
            if applied and tdur >= 0.1 and cum_dur > tdur + 0.05:
                offset = max(0.0, cum_dur - tdur)
                # After xfade, force timebase back to 1/fps so the next chained
                # xfade sees matching timebases on both inputs.
                fc += (
                    f";[{prev_label}][v{i}]xfade=transition={xftype}"
                    f":duration={tdur:.4f}:offset={offset:.4f},"
                    f"settb=1/{target_fps},setpts=PTS-STARTPTS[{out_label}]"
                )
                cum_dur += clip_durs[i] - tdur
            else:
                fc += f";[{prev_label}][v{i}]concat=n=2:v=1:a=0[{out_label}]"
                cum_dur += clip_durs[i]
            prev_label = out_label
    if title_path:
        cmd += ["-i", title_path]
        fc += (f";[{n}:v]scale={out_w}:{out_h}:flags=lanczos,fps={target_fps},settb=1/{target_fps}[title]"
               f";[{prev_label}][title]overlay=0:0:eof_action=pass,format=yuv420p[vout]")
    else:
        fc += f";[{prev_label}]copy[vout]"

    cmd += ["-filter_complex", fc, "-map", "[vout]"]

    # ── Video-only pass (VideoToolbox → libx264 fallback) ─────────────────────
    tmp_vid = tempfile.NamedTemporaryFile(delete=False, suffix="_4k_vid.mp4")
    tmp_vid.close()

    def _run_video_pass(extra_enc_args: list) -> subprocess.CompletedProcess:
        full_cmd = cmd + ["-an"] + extra_enc_args + ["-fps_mode", "cfr", tmp_vid.name]
        return subprocess.run(full_cmd, capture_output=True, text=True)

    result = _run_video_pass(["-c:v", "h264_videotoolbox", "-b:v", "50M"])
    if result.returncode != 0:
        print(f"[4K] VideoToolbox failed (rc={result.returncode}), retrying with libx264…")
        result = _run_video_pass(["-c:v", "libx264", "-preset", "slow", "-crf", "18"])
    if result.returncode != 0:
        try:
            os.remove(tmp_vid.name)
        except Exception:
            pass
        raise RuntimeError(f"4K video pass failed (both VideoToolbox and libx264):\n{(result.stderr or '')[-1200:]}")

    # ── Mux 4K video + proxy audio track ─────────────────────────────────────
    tmp_4k = tempfile.NamedTemporaryFile(delete=False, suffix="_4k_final.mp4")
    tmp_4k.close()
    mux = [
        "ffmpeg", "-y",
        "-i", tmp_vid.name,
        "-i", proxy_output_path,
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        tmp_4k.name,
    ]
    try:
        r = subprocess.run(mux, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Audio mux failed:\n{(r.stderr or '')[-600:]}")
    finally:
        try:
            os.remove(tmp_vid.name)
        except Exception:
            pass

    print(f"✅ 4K re-render complete → {out_w}×{out_h}  {tmp_4k.name}")
    return tmp_4k.name
