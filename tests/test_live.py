import shutil
import subprocess
import time

import pytest

from cctvgate.video import AI_H, AI_W, hide_password, live_keyframes

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=10:duration=10",
                    "-g", "10", "-c:v", "libx264", str(path)], check=True)
    return str(path)


def test_password_is_hidden():
    text = hide_password("rtsp://admin:p@ss@192.0.2.1/live: 401 Unauthorized")
    assert text == "rtsp://***@192.0.2.1/live: 401 Unauthorized"
    assert hide_password("rtsp://192.0.2.1/live") == "rtsp://192.0.2.1/live"


@needs_ffmpeg
def test_reconnects_when_the_stream_ends(clip):
    messages = []
    images = live_keyframes(clip, retry=0, log=messages.append)
    # Images may be dropped, but one connection never gives more than the 10 keyframes of the clip.
    for _ in range(21):
        _, image = next(images)
        assert image.shape == (AI_H, AI_W, 3)
    images.close()
    assert messages.count("connected") >= 2
    assert any("stream ended" in m for m in messages)


@needs_ffmpeg
def test_slow_reader_skips_old_images(clip):
    messages = []
    images = live_keyframes(clip, retry=0, log=messages.append)
    taken = 0
    while not any("stream ended" in m for m in messages):
        next(images)
        taken += 1
        time.sleep(1)       # by now ffmpeg has sent every remaining image
    images.close()
    assert taken - 1 <= 2   # the first and the newest; the last one taken is from the next connection


@needs_ffmpeg
def test_failure_is_reported_without_the_password():
    messages = []

    def log(text):
        messages.append(text)
        raise StopIteration
    with pytest.raises(RuntimeError):
        next(live_keyframes("rtsp://admin:secret@127.0.0.1:9/live", log=log))
    assert "secret" not in messages[0]
