"""Zone, change score, and the decision of when the AI should run."""
import json
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np

W, H = 480, 270   # size of the small image the gate works on
BLOCK = 10        # block side, in pixels of the small image


class Zone:
    """A fixed polygon in the image, in 0-1 coordinates from the top left."""

    def __init__(self, polygon):
        self.polygon = np.asarray(polygon, float)
        if self.polygon.ndim != 2 or self.polygon.shape[1] != 2 or len(self.polygon) < 3:
            raise ValueError("a zone needs at least 3 [x, y] points")
        if self.polygon.min() < 0 or self.polygon.max() > 1:
            raise ValueError("zone coordinates must be between 0 and 1")
        self._mask = self.mask()

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["polygon"])

    @classmethod
    def full(cls):
        """The whole image, for cameras that do not move."""
        return cls([[0, 0], [1, 0], [1, 1], [0, 1]])

    def mask(self, w=W, h=H):
        """1 inside the zone and on its border, 0 elsewhere."""
        px, py = np.meshgrid(np.arange(w), np.arange(h))
        corners = np.round(self.polygon * [w, h])
        inside, border = np.zeros((h, w), bool), np.zeros((h, w), bool)
        for (x1, y1), (x2, y2) in zip(corners, np.roll(corners, -1, 0)):
            dx, dy = x2 - x1, y2 - y1
            cross = dx * (py - y1) - dy * (px - x1)
            if dy:      # count the edges to the right of each pixel; an odd number means inside
                inside ^= ((y1 > py) != (y2 > py)) & (cross * np.sign(dy) > 0)
            border |= ((np.abs(cross) * 2 <= max(abs(dx), abs(dy)))
                       & (px >= min(x1, x2)) & (px <= max(x1, x2)) & (py >= min(y1, y2)) & (py <= max(y1, y2)))
        return (inside | border).astype(np.uint8)

    def contains(self, box, min_overlap=0.3):
        """Does the zone cover enough of the box (x1, y1, x2, y2 in 0-1)?"""
        x1, y1, x2, y2 = box
        m = self._mask
        part = m[int(y1 * H):max(int(y2 * H), int(y1 * H) + 1), int(x1 * W):max(int(x2 * W), int(x1 * W) + 1)]
        return bool(part.size and part.mean() > min_overlap)


@lru_cache(maxsize=32)
def _area_weights(size, out):
    """Which source rows each output row averages, and with what weight."""
    edges = np.arange(out + 1) * size / out
    index = np.floor(edges[:-1]).astype(int)[:, None] + np.arange(int(np.ceil(size / out)) + 1)
    overlap = np.minimum(index + 1, edges[1:, None]) - np.maximum(index, edges[:-1, None])
    weight = np.clip(overlap, 0, None) * out / size
    return np.minimum(index, size - 1), weight.astype(np.float32)


def _shrink_rows(image, out):
    result = np.empty((out, image.shape[1]), np.float32)
    for row, index, weight in zip(result, *_area_weights(len(image), out)):
        row[:] = weight @ image[index].astype(np.float32)
    return result


def shrink(frame):
    """Grey 480x270 version of a BGR or grey uint8 frame. Every source pixel counts."""
    if frame.shape == (H, W):
        return frame
    small = _shrink_rows(frame.reshape(len(frame), -1), H)
    if frame.ndim == 3:
        small = (small.reshape(-1, 3) @ np.array([0.114, 0.587, 0.299], np.float32)).reshape(H, -1)
    small = _shrink_rows(small.T, W).T
    return np.clip(small + 0.5, 0, 255).astype(np.uint8)


def _smooth(image):
    """Light 5x5 blur that hides sensor noise."""
    p = np.pad(image, 2, mode="reflect")
    p = (p[:-4] + p[4:] + 4 * (p[1:-3] + p[3:-1]) + 6 * p[2:-2]) / 16
    return (p[:, :-4] + p[:, 4:] + 4 * (p[:, 1:-3] + p[:, 3:-1]) + 6 * p[:, 2:-2]) / 16


def _local_mean(image, size=41):
    """Mean of the size x size square around every pixel, from running sums."""
    total = np.pad(image, size // 2, mode="reflect")
    for _ in range(2):
        c = np.cumsum(total, 0, dtype=np.float64)
        c[size:] -= c[:-size].copy()
        total = c[size - 1:].T
    return (total / size ** 2).astype(np.float32)


def _block_means(image):
    h, w = image.shape
    return image.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean((1, 3))


class RollingMedian:
    """Per-pixel median of the last `size` images.

    Every pixel keeps its values sorted, so a new image costs one removal and one insertion
    instead of a full sort. The result is identical to `np.median` over the same images.
    """

    def __init__(self, size):
        self.size, self.past, self.sorted = size, deque(), []

    def __len__(self):
        return len(self.past)

    def push(self, image):
        s = self.sorted
        if len(self.past) == self.size:
            old = self.past.popleft()
            for i in range(len(s) - 1):
                np.copyto(s[i], s[i + 1], where=s[i] >= old)
            s.pop()
        carry = image.copy()
        for i, plane in enumerate(s):
            s[i], carry = np.minimum(plane, carry), np.maximum(plane, carry, out=carry)
        s.append(carry)
        self.past.append(image)

    def median(self):
        n = len(self.sorted)
        return (self.sorted[(n - 1) // 2] + self.sorted[n // 2]) / 2


class ChangeScorer:
    """How much the zone differs from the median of the last `history` images."""

    def __init__(self, zone, history=30, warmup=10):
        m = zone._mask
        rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        top, bottom = rows[0] // BLOCK * BLOCK, -(-(rows[-1] + 1) // BLOCK) * BLOCK
        left, right = cols[0] // BLOCK * BLOCK, -(-(cols[-1] + 1) // BLOCK) * BLOCK
        self.crop = np.s_[top:bottom, left:right]        # only this part of the image is compared
        self.blocks = _block_means(m[self.crop].astype(np.float32)) > 0.5
        if self.blocks.sum() < 4:
            raise ValueError("the zone is too small")
        self.past = RollingMedian(history)
        self.warmup = warmup

    def __call__(self, gray):
        """Score one image from `shrink`, or None while there is too little history."""
        g = _smooth(gray.astype(np.float32))
        g = (g - _local_mean(g))[self.crop]             # remove the effect of overall brightness
        score = None
        if len(self.past) >= self.warmup:
            diff = np.abs(g - self.past.median())
            values = _block_means(diff)[self.blocks]
            score = float(np.sort(values)[-4:].mean())  # mean of the 4 most changed blocks
        self.past.push(g)
        return score


class Gate:
    """Decides when the AI runs. The threshold follows the scores seen while nobody is there.

    k:      sensitivity; higher means the AI rests more and misses more
    warmup: seconds at the start during which the AI always runs
    hold:   seconds the AI keeps running after it last saw a person
    peek:   longest rest in seconds
    memory: number of quiet scores to remember
    unsure: how long, after a certain sighting, an unsure answer still keeps the AI running
    """

    def __init__(self, k=0.0, warmup=60, hold=10, peek=30, memory=150, unsure=60):
        self.k, self.warmup, self.hold, self.peek = k, warmup, hold, peek
        self.unsure = unsure
        self.last_seen = float("-inf")
        self.quiet = deque(maxlen=memory)
        self.start = self.last_run = self._pending = None
        self.hold_until = float("-inf")

    @property
    def threshold(self):
        if len(self.quiet) < 5:
            return None
        q = np.array(self.quiet)
        mid = np.median(q)
        return float(mid + self.k * max(np.median(np.abs(q - mid)), 0.1))

    def _reason(self, t, score):
        limit = self.threshold
        if t - self.start < self.warmup or limit is None:
            return "warmup"
        if t < self.hold_until:
            return "hold"
        if score is not None and score > limit:
            return "change"
        if t - self.last_run >= self.peek:
            return "peek"
        return None

    def check(self, t, score):
        """Why the AI should run now ("warmup", "hold", "change", "peek"), or None to rest."""
        if self.start is None:
            self.start = t
        reason = self._reason(t, score)
        if reason:
            self.last_run, self._pending = t, (t, score)
        elif score is not None:
            # Scores seen while resting count too. Otherwise the memory only holds the high scores
            # that woke the AI, the threshold creeps up, and the gate slowly goes blind.
            self.quiet.append(score)
        return reason

    def report(self, person_seen):
        """Tell the gate what the AI found after `check` returned a reason: True, False, or None if unsure.

        An unsure answer is never learned as normal.
        """
        if self._pending is None:
            raise RuntimeError("report() needs a check that asked for the AI first")
        (t, score), self._pending = self._pending, None
        if person_seen:
            self.last_seen = t
        if person_seen or (person_seen is None and t - self.last_seen <= self.unsure):
            self.hold_until = t + self.hold
        elif person_seen is not None and score is not None:
            self.quiet.append(score)


class CameraGate:
    """One gate per camera. Ask `needs_ai` for each frame, then `report` the AI's answer.

    interval: seconds between frames that are looked at; faster frames are skipped.
    Other keyword arguments go to `Gate`.
    """

    def __init__(self, zone=None, interval=2.0, **gate_options):
        self.scorer = ChangeScorer(zone or Zone.full())
        self.gate = Gate(**gate_options)
        self.interval = interval
        self.reason = None
        self._last = float("-inf")

    def needs_ai(self, t, frame):
        """True if the AI should look at this frame. `t` is in seconds and must not go backwards."""
        self.reason = None
        if t - self._last < self.interval * 0.95:
            return False
        self._last = t
        self.reason = self.gate.check(t, self.scorer(shrink(frame)))
        return self.reason is not None

    def report(self, person_seen):
        """True if the AI saw a person, False if not, None if it is unsure."""
        self.gate.report(None if person_seen is None else bool(person_seen))
