# moviepy_compat.py
"""Lets MoviePy open clips that carry a camera timecode track.

FFmpeg 8 lists such a clip's streams one level deeper, under a line like
"Stream group #0:0[0x3]: Track Reference:". MoviePy takes that line for a
stream, can't read it and refuses the clip.
"""


def ungroup_streams(infos: str) -> str:
    """The text of `ffmpeg -i` with stream groups flattened to the old layout."""
    out, in_group = [], False
    for line in infos.splitlines():
        if line.lstrip().startswith("Stream group #"):
            in_group = True
            continue
        if in_group and line.startswith("    "):
            line = line[2:]
        else:
            in_group = False
        out.append(line)
    return "\n".join(out)


def apply() -> None:
    from moviepy.video.io import ffmpeg_reader

    parser = getattr(ffmpeg_reader, "FFmpegInfosParser", None)
    if parser is None or getattr(parser, "_ungroups_streams", False):
        return
    original = parser.__init__

    def __init__(self, infos, *args, **kwargs):
        original(self, ungroup_streams(infos), *args, **kwargs)

    parser.__init__ = __init__
    parser._ungroups_streams = True
