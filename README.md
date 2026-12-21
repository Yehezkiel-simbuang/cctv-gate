# cctv-gate

An experiment: can a camera AI sleep until something changes, without missing anyone?

**Short answer: it saves work, but we could not show that it beats a simple timer.** If you run a small model such as YOLO11n, waking it every 10 seconds is simpler and did about as well on our live camera.

`cctvgate` is a small Python library that checks each image first and wakes the AI only when the picture looks different from usual.

![An image goes to the gate. If it changed more than usual, your AI looks for a person. If not, the AI rests.](docs/how-it-works.svg)

- **Works with any AI** that can answer yes or no for an image.
- **Learns each camera by itself.** No training and no database, just about a minute of watching.
- **Light to install.** It needs only NumPy.

## Results

### Live camera

Two 10-minute tests on one indoor RTSP camera, with a person walking in and out. The reference is YOLO11n on every keyframe.

| | Test 1, dark then lit | Test 2, lit |
|---|---|---|
| CPU time, AI always on | 642 s | 692 s |
| CPU time, cctv-gate | 315 s (**51% less**) | 393 s (**43% less**) |
| AI runs, cctv-gate | 47% of images | 60% |
| AI runs, 10-second timer | 47% | 54% |
| Appearances noticed, cctv-gate | 5 of 6 | 6 of 7 |
| Appearances noticed, 10-second timer | 4.6 of 6 on average | 6 of 7 |

While the room was empty, before anyone came in, the gate ran the AI on only 5% to 9% of images. In test 2, a 20-second timer noticed all 7 appearances with the AI running on 48% of images, which is better than the gate.

These tests ran before the gate learned to handle an unsure AI. Replaying the same scores and answers with that change gives 5 of 6 (AI 48%) and 7 of 7 (AI 62%). Test 2 is what led to the change, so this is not independent proof.

The timer figures are replayed from the same recordings of scores and answers. Its CPU time was not measured.

### Public recordings

On 30 minutes of test video from three public indoor cameras, the gate did better than the timer:

| | AI runs on | Appearances noticed |
|---|---|---|
| Simple timer | 51% of images | 27 of 33 |
| Simple timer, more often | 56% | 31 of 33 |
| cctv-gate | 51% | 33 of 33 |

See [how it was measured](benchmarks/README.md).

### When it might still be worth it

We think a gate makes the most sense when the AI is expensive, for example a service that charges per image, and the scene is empty most of the time. We have not tested that.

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
        person_seen = my_detector(frame)    # your own AI: True, False, or None if unsure
        gate.report(person_seen)            # the gate learns from the answer
```

`frame` is a BGR or grey image of any size, as OpenCV gives you.

## How it learns

1. **Compare.** Each image gets a score: how much it differs from the last 30 images.
2. **Remember.** While nobody is there, the gate remembers the scores. That is what "normal" looks like.
3. **Wake.** A score well above normal wakes the AI.
4. **Adapt.** If the AI finds nobody, that score counts as normal too. A plant moving in the wind soon stops waking the AI. If the AI is unsure, nothing is learned.

For safety, the AI always runs during the first minute, for 10 seconds after it last saw a person, and at least once every 30 seconds.

## Settings

| Option | Default | What it does |
|---|---|---|
| `k` | 0 | Sensitivity. Higher saves more and misses more. Start at 0; the live tests used 5 |
| `interval` | 2 | Seconds between images that are checked |
| `warmup` | 60 | Seconds at the start when the AI always runs |
| `hold` | 10 | Seconds the AI stays on after it last saw a person |
| `unsure` | 60 | How many seconds after a certain sighting an unsure answer still keeps the AI on |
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

- Someone who sits still for about 30 seconds starts to blend into the background. The AI stays on while it still recognises them, but if it is unsure for more than a minute it goes back to sleep and only checks every 30 seconds.
- Quick passes through the picture were not tested on the live camera. That is where a gate should do best.
- Tested only on fixed indoor cameras. Rain, outdoor and moving cameras are untested, and night only briefly.
- Someone very small or far away may not change the picture enough to wake the AI.
- Anything that happens between two checked images is missed.
