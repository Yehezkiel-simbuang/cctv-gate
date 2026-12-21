# cctv-gate

Wake your camera AI only when something changes inside a fixed zone.

Running a detector on every image wastes work when little happens. `cctvgate` is a small Python library that sits in front of any AI model and answers one question per image: *does the AI need to look at this?*

It is meant for fixed cameras. A zone limits it to the part of the image you care about.

> **Status: experimental.** On three fixed indoor cameras the gate caught every event in the test while running the AI on 52% of the images. See [Benchmark](#benchmark).

## Install

Python 3.10 or newer. The library needs only NumPy.

```bash
git clone https://github.com/Yehezkiel-simbuang/cctv-gate.git
cd cctv-gate
pip install .            # library only
pip install ".[yolo]"    # adds YOLO and OpenCV for the command line tools
```

The command line tools also need `ffmpeg` and `ffprobe` on your PATH.

## Use it in your code

```python
from cctvgate import CameraGate, Zone

gate = CameraGate(Zone.load("zone.json"))   # one gate per camera

for seconds, frame in camera:                      # BGR or grey, any size
    if gate.needs_ai(seconds, frame):
        person_seen = my_detector(frame)           # any model you like
        gate.report(person_seen)                   # lets the gate adapt
```

Report only people inside the zone. `Zone.contains(box)` checks a detection box for you.

| Option | Default | Meaning |
|---|---|---|
| `interval` | 2 s | Frames that arrive faster than this are skipped |
| `k` | 0 | Higher means the AI rests more and misses more. The benchmark used 5 |
| `warmup` | 60 s | The AI always runs at the start |
| `hold` | 10 s | The AI keeps running this long after it last saw a person |
| `peek` | 30 s | Longest time the AI may rest |

## Define a zone

Draw a grid on the first image to read coordinates, from 0 to 1 starting at the top left:

```bash
cctvgate preview video.mp4 --out preview.jpg
```

Write the corners to a JSON file, then check it with `--zone`:

```json
{"polygon": [[0.2, 0.9], [0.4, 0.8], [0.6, 0.8], [0.8, 0.9]]}
```

You need to do this once per camera position. Without a zone, the whole image is used.

## How it works

```mermaid
flowchart LR
    F[Image] --> C{Zone changed more than usual?}
    C -->|no| R[AI rests]
    C -->|yes| A[Your AI: person in zone?]
    A -->|yes| H[Keep AI on for 10 s]
    A -->|no| T[Update threshold]
    R --> T
    T --> C
```

1. The image is reduced to 480x270 and overall brightness is removed.
2. The zone is compared with the median of the last 30 images. The score is the mean of the four most changed blocks.
3. The AI wakes when the score is above `median + k * MAD` of recent quiet scores (MAD is the median absolute deviation). These are plain statistics; no model is trained.
4. Warm-up, hold and peek limit what a wrong threshold can miss.

## Try it on a video

```bash
cctvgate run video.mp4 --zone zone.json
```

```
09:50  person in zone  (change)
10:00  zone empty      (hold)
AI ran on 110 of 302 keyframes (36%)
```

The command line tools decode keyframes only, usually one image every few seconds.

## Benchmark

### Data and method

20 minutes from each of three indoor cameras (G420, G421, G423) of the public [MEVA](https://mevadata.org) dataset: H.264, 1920x1072, a keyframe every 2 seconds. The zone is the whole image.

The reference is YOLO11n on every keyframe. An *event* is one appearance of a person, with short gaps merged. `k` was chosen on the first 10 minutes of each camera and tested on the next 10.

The baseline runs the AI on a fixed schedule with the same warm-up and hold rules, and never looks at the image. Where possible it gets at least as much AI time as the gate.

### Does the gate help?

| Test recording | Method | AI runs | Events caught | Images with a person caught |
|---|---|---|---|---|
| G420, stairs | Gate | 36% | 8 of 8 | 100% |
| | Schedule | 36% | 6 of 8 | 48% |
| G421, lobby | Gate | 57% | 9 of 9 | 100% |
| | Schedule | 59% | 9 of 9 | 90% |
| G423, corridor | Gate | 62% | 16 of 16 | 100% |
| | Schedule | 74% | 16 of 16 | 91% |
| **All** | **Gate** | **52%** | **33 of 33** | |
| | **Schedule** | **56%** | **31 of 33** | |

The gate did better on all three cameras. People were present in 10% to 32% of these images, and the warm-up alone takes about 10% of a 10-minute recording, so quieter and longer recordings should need less AI time. That has not been measured.

### Why look at the image at all?

Our first idea was to read video packet sizes, which needs no decoding. The table shows how well each signal separates images with and without a person (AUC: 0.5 is guessing, 1.0 is perfect).

| Test recording | Video packet size | Change in zone |
|---|---|---|
| G420 | 0.98 | **0.99** |
| G421 | 0.92 | **0.98** |
| G423 | 0.68 | **0.99** |

### Cost per keyframe

AMD laptop, YOLO11n at 1280 px on the CPU, 60 keyframes:

| Step | Time |
|---|---|
| Decode a keyframe | 11 ms |
| Gate | 21 ms |
| YOLO | 105 ms |

The gate has a cost of its own. Calculated from these times and the AI share above, total processing time falls by about 25%. The schedule costs less per image because it skips the gate, about 40%, but it missed more. The heavier your AI model is, the less the gate's own cost matters.

### Reproduce it

The script downloads about 1 GB, joins the clips and runs the benchmark. Expect the [saved output](benchmarks/meva-results.txt).

```bash
bash benchmarks/meva.sh
```

### Run it on your own recordings

Copy `bench.example.json`, edit it, then:

```bash
cctvgate label bench.json    # slow: YOLO on every keyframe, results are kept
cctvgate bench bench.json    # fast, repeat as often as you like
cctvgate speed video.mp4 --zone zone.json
```

Use original files from the camera or recorder. Re-encoding changes the packet sizes.

## Limitations

- The reference labels come from an AI too. We checked 24 samples by eye; one image labelled empty had a person cut off at the edge.
- The test set is small: 33 events, all indoors, in one building, on one morning.
- Anything that happens between two sampled images is missed.
- Shadows, plants and flags inside the zone can wake the AI.
- Night, rain, outdoor cameras and live streams are not covered by this benchmark. Neither are moving cameras, such as those on vehicles; do not assume it helps there.

## Development

```bash
pip install -e ".[dev]"
pytest
```

| Path | Contents |
|---|---|
| `cctvgate/core.py` | Zone, change score, gate |
| `cctvgate/video.py` | Keyframes and packet sizes through ffmpeg |
| `cctvgate/detector.py` | YOLO wrapper for the command line tools |
| `cctvgate/bench.py` | Labels, benchmark, timing |
| `benchmarks/` | Config, script and saved output of the benchmark |
| `tests/` | Tests on synthetic images |

## Credits

The benchmark uses the [MEVA dataset](https://mevadata.org), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files come from release `drops-123-r13`, 7 March 2018, 09:15 to 09:35. No MEVA video is included here.

## License

[AGPL-3.0](LICENSE). The optional YOLO detector, [Ultralytics](https://github.com/ultralytics/ultralytics), is also under AGPL-3.0.
