import subprocess

import pytest

import moviepy_compat
from editor import generate_video
from media_probe import probe_size

# What FFmpeg 8 prints for a clip from a camera that records timecode.
GROUPED = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'clip.mp4':
  Metadata:
    major_brand     : isom
  Duration: 00:00:15.94, start: 0.000000, bitrate: 8393 kb/s
  Stream group #0:0[0x3]: Track Reference:
    Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(tv, bt709, progressive), 1920x1080, 8192 kb/s, 59.94 fps, 59.94 tbr, 60k tbn (default)
      Metadata:
        handler_name    : VideoHandler
        timecode        : 07:21:40;28
    Stream #0:2[0x3](eng): Data: none (tmcd / 0x64636D74), 0 kb/s
      Metadata:
        timecode        : 07:21:40;28
  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo, fltp, 192 kb/s (default)
    Metadata:
      handler_name    : SoundHandler
At least one output file must be specified
"""


@pytest.mark.filterwarnings("ignore")
def test_clip_with_camera_timecode_is_understood():
    from moviepy.video.io import ffmpeg_reader
    moviepy_compat.apply()
    moviepy_compat.apply()      # safe to repeat
    info = ffmpeg_reader.FFmpegInfosParser(GROUPED, "clip.mp4").parse()
    assert info["video_size"] == [1920, 1080] and info["video_fps"] == pytest.approx(59.94, abs=0.01)
    assert info["duration"] == pytest.approx(15.94) and info["audio_fps"] == 48000


def test_older_output_is_left_alone():
    plain = moviepy_compat.ungroup_streams(GROUPED)
    assert "Stream group" not in plain and "\n    Metadata:\n      handler_name    : VideoHandler" in plain
    assert moviepy_compat.ungroup_streams(plain) == plain


@pytest.mark.integration
@pytest.mark.parametrize("size", [(1280, 720), (3840, 2160)], ids=["hd", "4k"])
def test_edit_made_from_clips_with_timecode(tmp_path, require_ffmpeg, size):
    clips = []
    for i in range(2):
        clips.append(str(tmp_path / f"{i}.mp4"))
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "lavfi", "-i", f"testsrc=s={size[0]}x{size[1]}:r=60000/1001:d=2",
             "-f", "lavfi", "-i", "sine=r=48000:d=2", "-c:v", "libx264", "-preset", "ultrafast",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-timecode", "07:21:40;28", clips[-1]], check=True)
    out = generate_video(clips, "timecode", target_duration_sec=3, show_opening_card=False)
    assert probe_size(out) == size
