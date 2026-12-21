"""Benchmark: label every keyframe with the AI, then compare the gate with simpler schedules."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np

from .core import ChangeScorer, Gate, Zone, shrink
from .detector import MAYBE, SURE
from .video import keyframes, packets

K_VALUES = [0, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]
EVENT_TARGET = 0.95


def label_one(job):
    """Run the AI on EVERY keyframe of one video and store the result."""
    from .detector import PersonDetector
    video, weights, out = job
    ai, times, small, boxes = PersonDetector(weights), [], [], []
    for i, (t, frame) in enumerate(keyframes(video)):
        times.append(t)
        small.append(shrink(frame))
        boxes += [(i, *b) for b in ai(frame, MAYBE)]
    np.savez_compressed(out, t=times, small=np.array(small), boxes=np.array(boxes).reshape(-1, 6))
    return f"{Path(video).name}: {len(times)} keyframes, {len(boxes)} boxes"


def auc(pos, neg):
    """Chance that a random positive scores higher than a random negative."""
    if not len(pos) or not len(neg):
        return float("nan")
    s = np.sort(neg)
    return float(((np.searchsorted(s, pos, "left") + np.searchsorted(s, pos, "right")) / 2).mean() / len(s))


def find_events(present, gap=2):
    """Merge keyframes with a person into [first, last] events, bridging gaps of up to `gap` keyframes."""
    out = []
    for i in np.flatnonzero(present):
        if out and i - out[-1][1] <= gap + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def simulate(times, scores, present, unsure=None, **gate_options):
    """Replay a labelled recording through the gate. `unsure` marks images where the AI had doubts."""
    unsure = np.zeros(len(times), bool) if unsure is None else unsure
    gate, ran = Gate(**gate_options), []
    for t, score, person, doubt in zip(times, scores, present, unsure):
        ran.append(gate.check(t, score) is not None)
        if ran[-1]:
            gate.report(True if person else None if doubt else False)
    ran, events = np.array(ran), find_events(present)
    return {"ai": float(ran.mean()), "frames": float(ran[present].mean()) if present.any() else float("nan"),
            "events": sum(bool(ran[a:b + 1].any()) for a, b in events), "n_events": len(events)}


def periodic(times, present, unsure, min_ai):
    """Fair baseline: same warmup and hold, no image input, at least as much AI time as the gate."""
    for peek in range(60, 0, -2):
        r = simulate(times, [0.0] * len(times), present, unsure, k=1e9, peek=peek)
        if r["ai"] >= min_ai:
            break
    return {**r, "peek": peek}


def load(item, cache):
    d, zone = np.load(cache), Zone.load(item["zone"]) if item.get("zone") else Zone.full()
    n = len(d["t"])
    present, unsure = np.zeros(n, bool), np.zeros(n, bool)
    for i, *box, conf in d["boxes"]:
        if zone.contains(box):
            (present if conf >= SURE else unsure)[int(i)] = True
    scorer = ChangeScorer(zone)
    scores = [scorer(g) for g in d["small"]]
    _, size, key = packets(item["video"])
    starts = np.flatnonzero(key)
    packet = np.array([size[a + 1:b].mean() if b > a + 1 else np.nan
                       for a, b in zip(starts, [*starts[1:], len(size)])])[:n]
    s = np.array([np.nan if v is None else v for v in scores])
    ok = np.isfinite(s) & np.isfinite(packet)
    empty = ok & ~present & ~unsure
    return {**item, "t": d["t"], "scores": scores, "present": present, "unsure": unsure & ~present,
            "auc_zone": auc(s[ok & present], s[empty]), "auc_packet": auc(packet[ok & present], packet[empty])}


def evaluate(config, cache_dir):
    items = json.loads(Path(config).read_text(encoding="utf-8"))
    with ProcessPoolExecutor(min(4, len(items))) as ex:
        data = list(ex.map(load, items, [Path(cache_dir) / f"{i['name']}.npz" for i in items]))

    def total(rows):
        return (f"AI runs {np.mean([r['ai'] for r in rows]):4.0%}  "
                f"events {sum(r['events'] for r in rows)}/{sum(r['n_events'] for r in rows)}")
    tune = [d for d in data if d["split"] == "tune"]
    sweep = {k: [simulate(d["t"], d["scores"], d["present"], d["unsure"], k=k) for d in tune] for k in K_VALUES}
    good = [k for k, rows in sweep.items()
            if sum(r["events"] for r in rows) >= EVENT_TARGET * sum(r["n_events"] for r in rows)]
    best = max(good) if good else 0
    print(f"Choosing k on the 'tune' recordings (largest that catches >= {EVENT_TARGET:.0%} of events):")
    for k, rows in sweep.items():
        print(f"  k={k:<4} {total(rows)}{'   <- chosen' if k == best else ''}")
    if not good:
        print("  No value reached the target; using the most careful one.")
    print(f"\n{'recording':20s} {'split':5s} {'packet AUC':>10s} {'zone AUC':>8s} | gate: AI, events, frames"
          f"    | periodic: AI, events, frames")
    results = []
    for d in data:
        g = simulate(d["t"], d["scores"], d["present"], d["unsure"], k=best)
        p = periodic(d["t"], d["present"], d["unsure"], g["ai"])
        results.append((d["split"], g, p))
        cells = [f"{r['ai']:4.0%} {r['events']:>3}/{r['n_events']:<3} {r['frames']:5.0%}" for r in (g, p)]
        print(f"{d['name']:20s} {d['split']:5s} {d['auc_packet']:10.2f} {d['auc_zone']:8.2f} | {cells[0]:24s}"
              f"    | {cells[1]} (every {p['peek']} s)")
    test = [(g, p) for split, g, p in results if split == "test"]
    if test:
        print(f"\nTest recordings only\n  gate:     {total([g for g, _ in test])}\n  periodic: {total([p for _, p in test])}")


def speed(video, zone, weights, n=60):
    """Time each step on its own."""
    from .detector import PersonDetector
    start = time.perf_counter()
    frames = [f.copy() for _, f in islice(keyframes(video, n), n)]
    decode = (time.perf_counter() - start) / len(frames)
    scorer, ai = ChangeScorer(zone), PersonDetector(weights)
    for f in frames[:30]:
        scorer(shrink(f))
    for f in frames[:5]:
        ai(f)

    def per_frame(step):
        start = time.perf_counter()
        for f in frames:
            step(f)
        return (time.perf_counter() - start) / len(frames)
    gate, detect = per_frame(lambda f: scorer(shrink(f))), per_frame(ai)
    print(f"{len(frames)} keyframes, AI on {'GPU' if ai.device == 0 else 'CPU'}\n"
          f"  decode keyframe {decode * 1000:6.1f} ms (includes opening the file)\n"
          f"  gate            {gate * 1000:6.1f} ms\n  AI              {detect * 1000:6.1f} ms")
