# How the public recordings were measured

This page covers the public recordings only. The live camera test cannot be repeated by others, because its video was not kept.

## Data

20 minutes from each of three indoor cameras in the public [MEVA](https://mevadata.org) dataset: 1920x1072 H.264 with a keyframe every 2 seconds. Only keyframes are used, and the zone is the whole image.

The first 10 minutes of each camera were used to choose `k`, which came out as 10. The results come from the next 10 minutes. We had seen earlier results on that part before the last change to the gate, so it is no longer a fully blind test.

## Method

- **Reference:** YOLO11n on every keyframe. "33 of 33" therefore means every person YOLO noticed, not a guarantee that nobody was missed.
- **Unsure:** YOLO confidence from 0.15 to 0.4. Below that counts as nobody, above as a person.
- **Event:** one appearance of a person. Short gaps are merged.
- **Timer:** the same warm-up and hold rules as the gate, but it never looks at the picture. It gets at least as much AI time as the gate.

## Results per camera

| Camera | Method | AI runs | Events noticed | Images with a person that the AI saw |
|---|---|---|---|---|
| G420, stairs | Gate | 36% | 8 of 8 | 100% |
| G420, stairs | Timer | 36% | 6 of 8 | 48% |
| G421, lobby | Gate | 56% | 9 of 9 | 100% |
| G421, lobby | Timer | 56% | 9 of 9 | 89% |
| G423, corridor | Gate | 60% | 16 of 16 | 100% |
| G423, corridor | Timer | 60% | 12 of 16 | 79% |

With more AI time, 56% on average, the timer noticed 31 of 33.

Full output: [meva-results.txt](meva-results.txt), where the timer is called `periodic`.

People were present in 10% to 32% of these images, and the first minute alone is 10% of each recording. Quieter and longer recordings should need less AI time, but that has not been measured.

## Work per image

Measured on an AMD laptop with YOLO11n at 1280 px on the CPU:

| Step | Time |
|---|---|
| Decode | 11 ms |
| Gate | 21 ms |
| YOLO | 105 ms |

These totals are calculated, not measured directly. They come from these times and the share of images the AI ran on:

- Always on: 11 + 105 = 116 ms
- Gate: 11 + 21 + 51% of 105 = 86 ms
- Timer: 11 + 51% of 105 = 65 ms

With a heavier AI model, the gate's own 21 ms matters less.

## Limits

- The test is small: 33 events, one building, one morning.
- The reference comes from an AI. We checked 24 images by eye; one labelled empty had a person cut off at the edge.

## Repeat it

This downloads about 1 GB. Run it from the project folder after `pip install ".[yolo]"`, with ffmpeg installed:

```bash
bash benchmarks/meva.sh
```

For your own recordings, copy `bench.example.json`, edit it, then:

```bash
cctvgate label bench.json    # slow: runs YOLO on every keyframe
cctvgate bench bench.json    # fast
```

## Credits

[MEVA dataset](https://mevadata.org), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), release `drops-123-r13`, 7 March 2018, 09:15 to 09:35. No MEVA video is included here.
