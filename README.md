# cctv-gate

**Let your camera AI sleep until something changes.**

Most CCTV footage shows an empty room, yet the AI analyses every image. `cctvgate` is a small Python library that checks each image first and wakes the AI only when the picture looks different from usual.

![An image goes to the gate. If it changed more than usual, your AI looks for a person. If not, the AI rests.](docs/how-it-works.svg)

- **Works with any AI.** YOLO, a cloud API, or your own model.
- **Learns each camera by itself.** No training and no database, just about a minute of watching.
- **Light to install.** It needs only NumPy.

## Results

One hour of public CCTV video from three indoor cameras: the first half to tune, the second half to test.

| | AI runs on | People noticed | Work per image |
|---|---|---|---|
| AI always on | 100% of images | 33 of 33 | 116 ms |
| Simple timer | 56% | 31 of 33 | about 70 ms |
| **cctv-gate** | **52%** | **33 of 33** | **about 87 ms** |

Compared with an AI that is always on, the AI runs **48% less** and total work drops by **about 25%**. A simple timer, which wakes the AI every few seconds without looking at the picture, is cheaper still, but it missed two people.

This is an early project with a small test. See [how it was measured](benchmarks/README.md), and try it on your own cameras first.

## Install

Python 3.10 or newer:

```bash
pip install git+https://github.com/Yehezkiel-simbuang/cctv-gate.git
```

## Use

```python
from cctvgate import CameraGate

gate = CameraGate(k=5)                      # one gate per camera

for seconds, frame in camera:               # your own video source
    if gate.needs_ai(seconds, frame):
        person_seen = my_detector(frame)    # your own AI, returns True or False
        gate.report(person_seen)            # the gate learns from the answer
```

`frame` is a BGR or grey image of any size, as OpenCV gives you.

## How it learns

1. **Compare.** Each image gets a score: how much it differs from the last 30 images.
2. **Remember.** While nobody is there, the gate remembers the scores. That is what "normal" looks like.
3. **Wake.** A score well above normal wakes the AI.
4. **Adapt.** If the AI finds nobody, that score counts as normal too. A plant moving in the wind soon stops waking the AI.

For safety, the AI always runs during the first minute, for 10 seconds after it last saw a person, and at least once every 30 seconds.

## Settings

| Option | Default | What it does |
|---|---|---|
| `k` | 0 | Sensitivity. Higher saves more and misses more. Start at 0; the test above used 5 |
| `interval` | 2 | Seconds between images that are checked |
| `warmup` | 60 | Seconds at the start when the AI always runs |
| `hold` | 10 | Seconds the AI stays on after it last saw a person |
| `peek` | 30 | Longest time in seconds that the AI may sleep |

To watch only part of the picture, give the corners of a zone, from 0 to 1 starting at the top left:

```python
from cctvgate import CameraGate, Zone

zone = Zone([[0.2, 0.5], [0.8, 0.5], [0.8, 1.0], [0.2, 1.0]])
gate = CameraGate(zone, k=5)
```

## Try it on a video

This needs [ffmpeg](https://ffmpeg.org) and the YOLO extra:

```bash
git clone https://github.com/Yehezkiel-simbuang/cctv-gate.git
cd cctv-gate
pip install ".[yolo]"
cctvgate run video.mp4 --k 5
```

```
09:50  person in zone  (change)
10:00  zone empty      (hold)
AI ran on 110 of 302 keyframes (36%)
```

## Watch a live camera

`watch` takes any address that ffmpeg can open, such as RTSP:

```bash
cctvgate watch "rtsp://user:password@192.0.2.10/stream" --k 5
```

```
2026-12-21 23:19:08  connected
2026-12-21 23:19:23  person in zone  (warmup)
2026-12-21 23:19:27  zone empty      (warmup)
2026-12-21 23:19:29  stream ended, reconnecting in 5 s
```

It decodes keyframes only, skips old images when the AI is slow, and reconnects by itself. Expect a delay of a few keyframes: 4 to 8 seconds in our tests, with a keyframe every 2 seconds. The password is never printed, but other programs on the same computer can see it in the process list.

In your own code, `cctvgate.video.live_keyframes(url)` gives you the same images to use with `CameraGate(interval=1.5)`.

## Good to know

- Live streams were tested with a video sent over a local network connection, not yet with a real RTSP camera.
- Tested only on fixed indoor cameras in daytime. Night, rain, outdoor and moving cameras are untested.
- Someone very small or far away may not change the picture enough to wake the AI.
- Anything that happens between two checked images is missed.

## License

[AGPL-3.0](LICENSE)
