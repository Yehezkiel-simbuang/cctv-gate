"""Command line interface."""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .core import CameraGate, Zone
from .detector import MAYBE, answer


def zone_from(path):
    return Zone.load(path) if path else Zone.full()


def cmd_preview(args):
    try:
        import cv2
    except ImportError:
        sys.exit("preview needs OpenCV. Install it with: pip install opencv-python")
    from .video import keyframes
    _, frame = next(keyframes(args.video, 1))
    frame = frame.copy()
    h, w = frame.shape[:2]
    for i in range(1, 10):
        x, y = w * i // 10, h * i // 10
        cv2.line(frame, (x, 0), (x, h), (90, 90, 90), 1)
        cv2.line(frame, (0, y), (w, y), (90, 90, 90), 1)
        cv2.putText(frame, f".{i}", (x + 3, 14), 0, 0.5, (0, 255, 255), 1)
        cv2.putText(frame, f".{i}", (3, y - 3), 0, 0.5, (0, 255, 255), 1)
    if args.zone:
        cv2.polylines(frame, [np.round(Zone.load(args.zone).polygon * [w, h]).astype(np.int32)], True, (0, 0, 255), 3)
    if not cv2.imwrite(args.out, frame):
        sys.exit(f"could not write {args.out}")
    print("saved", args.out)


def follow(images, gate, zone, detect, stamp):
    """Run the gate and the AI over images, and print every change between "person" and "empty"."""
    total, ran, present = 0, 0, False
    try:
        for t, frame in images:
            total += 1
            if not gate.needs_ai(t, frame):
                continue
            ran += 1
            sure = answer(max((box[4] for box in detect(frame, MAYBE) if zone.contains(box[:4])), default=0))
            gate.report(sure)
            seen = bool(sure)
            if seen != present:
                print(f"{stamp(t)}  {'person in zone' if seen else 'zone empty':14s}  ({gate.reason})", flush=True)
                present = seen
    except KeyboardInterrupt:
        pass
    print(f"AI ran on {ran} of {total} keyframes ({ran / max(total, 1):.0%})")


def cmd_run(args):
    from .detector import PersonDetector
    from .video import keyframes
    zone = zone_from(args.zone)
    follow(keyframes(args.video), CameraGate(zone, interval=0, k=args.k), zone, PersonDetector(args.weights),
           lambda t: f"{int(t) // 60:02d}:{int(t) % 60:02d}")


def cmd_watch(args):
    from .detector import PersonDetector
    from .video import hide_password, live_keyframes

    def now(_=None):
        return time.strftime("%Y-%m-%d %H:%M:%S")

    def images():
        start = time.monotonic()
        for item in live_keyframes(args.url, stall=args.stall,
                                   log=lambda text: print(f"{now()}  {text}", flush=True)):
            yield item
            if args.seconds and time.monotonic() - start >= args.seconds:
                return
    zone, detect = zone_from(args.zone), PersonDetector(args.weights)
    print(f"{now()}  opening {hide_password(args.url)}, stop with Ctrl+C", flush=True)
    # Keyframes arrive a little early or late, so an interval of exactly 2 s would skip some of them.
    follow(images(), CameraGate(zone, interval=1.5, k=args.k), zone, detect, now)


def cmd_label(args):
    from .bench import label_one
    out = Path(args.cache)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i["video"], args.weights, out / f"{i['name']}.npz")
            for i in json.loads(Path(args.config).read_text(encoding="utf-8"))]
    todo = [j for j in jobs if args.force or not j[2].exists()]
    print(f"{len(jobs) - len(todo)} already labelled, {len(todo)} to do", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex:
        for line in ex.map(label_one, todo):
            print(line, flush=True)


def cmd_bench(args):
    from .bench import evaluate
    evaluate(args.config, args.cache)


def cmd_speed(args):
    from .bench import speed
    speed(args.video, zone_from(args.zone), args.weights)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="cctvgate", description="Wake a camera AI only when a fixed zone changes.")
    commands = parser.add_subparsers(required=True, metavar="command")

    def add(name, fn, text):
        c = commands.add_parser(name, help=text, description=text)
        c.set_defaults(fn=fn)
        return c

    c = add("preview", cmd_preview, "draw a grid and the zone on one keyframe")
    c.add_argument("video")
    c.add_argument("--zone")
    c.add_argument("--out", default="preview.jpg")
    c = add("run", cmd_run, "run the gate and YOLO on one video")
    c.add_argument("video")
    c.add_argument("--zone", help="zone JSON; default is the whole image")
    c.add_argument("--k", type=float, default=0.0, help="higher: AI rests more, misses more")
    c.add_argument("--weights", default="yolo11n.pt")
    c = add("watch", cmd_watch, "run the gate and YOLO on a live stream, reconnecting when it drops")
    c.add_argument("url", help="for example rtsp://user:password@192.0.2.10/stream")
    c.add_argument("--zone", help="zone JSON; default is the whole image")
    c.add_argument("--k", type=float, default=0.0, help="higher: AI rests more, misses more")
    c.add_argument("--stall", type=float, default=30, help="reconnect after this many seconds without an image")
    c.add_argument("--seconds", type=float, help="stop after this long; default is to run until Ctrl+C")
    c.add_argument("--weights", default="yolo11n.pt")
    c = add("label", cmd_label, "run YOLO on every keyframe to get reference labels")
    c.add_argument("config")
    c.add_argument("--cache", default="out")
    c.add_argument("--jobs", type=int, default=4)
    c.add_argument("--force", action="store_true", help="label again even if a result exists")
    c.add_argument("--weights", default="yolo11n.pt")
    c = add("bench", cmd_bench, "compare the gate with the reference labels")
    c.add_argument("config")
    c.add_argument("--cache", default="out")
    c = add("speed", cmd_speed, "time each step")
    c.add_argument("video")
    c.add_argument("--zone")
    c.add_argument("--weights", default="yolo11n.pt")
    args = parser.parse_args()
    args.fn(args)
