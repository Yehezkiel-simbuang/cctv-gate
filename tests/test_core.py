import numpy as np
import pytest

from cctvgate import CameraGate, ChangeScorer, Gate, Zone
from cctvgate.core import RollingMedian
from cctvgate.bench import auc, find_events
from cctvgate.core import H, W, shrink

LOWER = Zone([[0.2, 0.6], [0.8, 0.6], [0.8, 1], [0.2, 1]])


def scene(rng, person=None, brightness=0):
    image = np.full((H, W), 100.0) + rng.normal(0, 2, (H, W)) + brightness
    if person:
        x, y = person
        image[y:y + 40, x:x + 20] = 220
    return np.clip(image, 0, 255).astype(np.uint8)


def score_after_quiet(**change):
    rng, scorer = np.random.default_rng(0), ChangeScorer(LOWER)
    quiet = [scorer(scene(rng)) for _ in range(20)]
    return max(s for s in quiet if s is not None), scorer(scene(rng, **change))


def quiet_gate(k=3):
    gate = Gate(k=k)
    for t in range(0, 70, 2):
        if gate.check(t, 1.0 + 0.1 * (t % 4)):
            gate.report(False)
    return gate


def test_person_in_zone_raises_score():
    quiet, score = score_after_quiet(person=(240, 200))
    assert score > 10 * quiet


def test_person_outside_zone_is_ignored():
    quiet, score = score_after_quiet(person=(20, 20))
    assert score < 2 * quiet


def test_even_brightness_change_is_ignored():
    quiet, score = score_after_quiet(brightness=40)
    assert score < 2 * quiet


def test_ai_rests_when_quiet():
    assert quiet_gate().check(70, 1.0) is None


def test_ai_wakes_on_change():
    assert quiet_gate().check(70, 9.0) == "change"


def test_ai_keeps_running_while_person_stands_still():
    gate = quiet_gate()
    gate.check(70, 9.0)
    gate.report(True)
    assert gate.check(76, 1.0) == "hold"


def test_ai_peeks_now_and_then():
    gate = quiet_gate()
    assert "peek" in [gate.check(t, 1.0) for t in range(70, 102, 2)]


def test_person_does_not_raise_threshold():
    gate = quiet_gate()
    before = gate.threshold
    for t in range(70, 200, 2):
        if gate.check(t, 50.0):
            gate.report(True)
    assert gate.threshold == before


def test_threshold_adapts_to_new_conditions():
    gate = quiet_gate()
    for t in range(70, 270, 2):
        if gate.check(t, 8.0):
            gate.report(False)
    assert gate.check(270, 8.0) != "change"


def test_threshold_does_not_creep_up():
    """With k=0 and random quiet scores the AI should run about half the time, not less and less."""
    rng, gate, ran = np.random.default_rng(0), Gate(k=0, peek=1e9), []
    for t in range(0, 4000, 2):
        ran.append(gate.check(t, float(rng.normal(5, 1))) is not None)
        if ran[-1]:
            gate.report(False)
    assert 0.4 < np.mean(ran[-1000:]) < 0.55


def test_report_without_check_is_an_error():
    with pytest.raises(RuntimeError):
        Gate().report(True)


def test_camera_gate_wakes_for_a_person():
    rng, gate = np.random.default_rng(0), CameraGate(LOWER, k=6)
    for t in range(0, 200, 2):
        if gate.needs_ai(t, scene(rng)):
            gate.report(False)
    assert not gate.needs_ai(200, scene(rng)) or gate.reason == "peek"
    assert gate.needs_ai(202, scene(rng, person=(240, 200)))


def test_camera_gate_skips_frames_between_intervals():
    rng, gate = np.random.default_rng(0), CameraGate(interval=2)
    assert gate.needs_ai(0, scene(rng))
    gate.report(False)
    assert not gate.needs_ai(0.04, scene(rng))
    assert gate.needs_ai(2, scene(rng))


def test_colour_frames_of_any_size_work():
    assert CameraGate().needs_ai(0, np.zeros((720, 1280, 3), np.uint8))


@pytest.mark.parametrize("polygon", [[[0, 0], [1, 1]], [[0, 0], [2, 0], [0, 1]]])
def test_bad_zone_is_rejected(polygon):
    with pytest.raises(ValueError):
        Zone(polygon)


def test_events_and_auc():
    assert find_events(np.array([1, 0, 0, 1, 0, 0, 0, 1], bool)) == [[0, 3], [7, 7]]
    assert auc(np.array([3, 4]), np.array([1, 2])) == 1.0


def test_rolling_median_matches_numpy():
    # Small integers force many equal values, the hard case for removing the oldest one.
    rng, rolling, images = np.random.default_rng(1), RollingMedian(6), []
    for _ in range(40):
        images.append(rng.integers(0, 4, (9, 7)).astype(np.float32))
        rolling.push(images[-1])
        assert np.array_equal(rolling.median(), np.median(np.stack(images[-6:]), 0))


def test_zone_mask_covers_the_right_pixels():
    assert Zone.full().mask().all()
    square = Zone([[0.25, 0.5], [0.75, 0.5], [0.75, 1], [0.25, 1]]).mask()
    assert square[H // 2:, W // 4:W * 3 // 4 + 1].all()
    assert square.sum() == (H - H // 2) * (W // 2 + 1)


@pytest.mark.parametrize("shape", [(720, 1280, 3), (1072, 1920, 3), (540, 960), (200, 300)])
def test_shrink_keeps_flat_colour_and_average(shape):
    assert (shrink(np.full(shape, 90, np.uint8)) == 90).all()
    noisy = np.random.default_rng(0).integers(0, 256, shape[:2], np.uint8)
    assert abs(shrink(noisy).mean() - noisy.mean()) < 1


def test_unsure_answer_is_not_learned_as_normal():
    gate = quiet_gate()
    before = gate.threshold
    for t in range(70, 200, 2):
        if gate.check(t, 50.0):
            gate.report(None)
    assert gate.threshold == before


def test_doubt_keeps_the_ai_awake_only_for_a_while_after_a_person():
    gate = quiet_gate()
    gate.check(70, 9.0)
    gate.report(True)
    awake = []
    for t in range(72, 200, 2):         # the person sits still: low scores, and the AI is not certain
        awake.append(gate.check(t, 1.0) == "hold")
        if gate.last_run == t:
            gate.report(None)
    assert all(awake[:30])              # the first minute
    assert not any(awake[40:])          # a coat on a chair must not keep the AI awake forever


def test_doubt_without_a_person_does_not_hold():
    gate = quiet_gate()
    gate.check(70, 9.0)
    gate.report(None)
    assert gate.check(72, 1.0) is None
