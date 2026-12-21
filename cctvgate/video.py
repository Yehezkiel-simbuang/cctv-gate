"""Read video through ffmpeg, decoding keyframes only."""
import subprocess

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
