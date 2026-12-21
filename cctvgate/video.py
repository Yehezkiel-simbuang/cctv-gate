"""Read video through ffmpeg, decoding keyframes only."""
import queue
import re
import subprocess
import threading
import time

import numpy as np

AI_W, AI_H = 1280, 720


def packets(path):
    """(time, size in bytes, is keyframe) of every packet, without decoding any image."""
    out = subprocess.run(
        ["ffprobe", "-v", "fatal", "-select_streams", "v:0", "-show_entries", "packet=pts_time,size,flags",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    rows = [r.split(",") for r in out.splitlines() if r.count(",") >= 2 and not r.startswith("N/A")]
    if not rows:
        raise ValueError(f"no video packets in {path}")
    return (np.array([float(r[0]) for r in rows]), np.array([int(r[1]) for r in rows]),
            np.array(["K" in r[2] for r in rows]))


def keyframes(path, limit=None):
    """Yield (time, 1280x720 BGR image) for every keyframe."""
    t, _, key = packets(path)
    cmd = ["ffmpeg", "-v", "fatal", "-skip_frame", "nokey", "-i", str(path)]
    cmd += ["-frames:v", str(limit)] if limit else []
    cmd += ["-vf", f"scale={AI_W}:{AI_H}", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    size = AI_W * AI_H * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        for when in t[key] - t[0]:
            raw = p.stdout.read(size)
            if len(raw) < size:
                break
            yield float(when), np.frombuffer(raw, np.uint8).reshape(AI_H, AI_W, 3)
        p.stdout.close()
        p.terminate()


def hide_password(text):
    """Remove user:password from any address in the text."""
    return re.sub(r"(\w+://)[^/\s]*@", r"\1***@", text)


def live_keyframes(url, stall=30, retry=5, log=print):
    """Yield (time, 1280x720 BGR image) for the newest keyframe of a live stream, forever.

    If the caller is slow, older images are dropped instead of queued. The stream is reopened
    `retry` seconds after it ends, or after `stall` seconds without an image.
    Times come from time.monotonic().
    """
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    cmd += ["-rtsp_transport", "tcp"] if url.lower().startswith("rtsp") else []
    # One thread keeps the delay down, but the decoder may still hold back a few keyframes to sort them.
    cmd += ["-threads", "1", "-flags", "low_delay", "-skip_frame", "nokey", "-i", url, "-map", "0:v:0"]
    cmd += ["-vf", f"scale={AI_W}:{AI_H}", "-fps_mode", "passthrough", "-flush_packets", "1",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    size = AI_W * AI_H * 3

    def read_images(pipe, newest):
        while len(raw := pipe.read(size)) == size:
            item = time.monotonic(), np.frombuffer(raw, np.uint8).reshape(AI_H, AI_W, 3)
            try:
                newest.get_nowait()     # drop the image nobody has taken yet
            except queue.Empty:
                pass
            newest.put(item)
        newest.put(None)

    def read_errors(pipe, errors):
        for line in pipe:
            errors[:] = [line.decode("utf-8", "replace").strip()]

    while True:
        newest, errors = queue.Queue(), []
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        threads = [threading.Thread(target=read_images, args=(process.stdout, newest), daemon=True),
                   threading.Thread(target=read_errors, args=(process.stderr, errors), daemon=True)]
        for thread in threads:
            thread.start()
        connected = False
        try:
            while (item := newest.get(timeout=stall)) is not None:
                if not connected:
                    connected = True
                    log("connected")
                yield item
            reason = "stream ended"
        except queue.Empty:
            reason = f"no image for {stall} s"
        finally:                        # also runs when the caller stops early
            process.kill()
            process.wait()
            for thread in threads:
                thread.join(5)
            process.stdout.close()
            process.stderr.close()
        detail = f" ({hide_password(errors[0])})" if errors else ""
        log(f"{reason}{detail}, reconnecting in {retry} s")
        time.sleep(retry)
