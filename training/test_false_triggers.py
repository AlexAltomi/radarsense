"""The detector copy must behave like GestureDetector.kt, and the rates must add up."""
import numpy as np
import pytest
from false_triggers import Detector, fires_in_run, per_minute, summarize, window_starts

G, H, NONE = 2, 3, 0


def ms(value):
    return value * 1_000_000


def feed(detector, *steps):
    return [detector.on_prediction(cls, conf, ms(t)) for cls, conf, t in steps]


def test_two_confident_equal_predictions_fire_once():
    assert feed(Detector(), (G, 0.8, 0), (G, 0.8, 100), (G, 0.95, 200)) == [None, G, None]


def test_different_or_weak_predictions_do_not_fire():
    assert feed(Detector(), (G, 0.95, 0), (H, 0.95, 100), (G, 0.95, 200)) == [None] * 3
    assert feed(Detector(), (G, 0.79, 0), (G, 0.95, 100), (G, 0.79, 200), (G, 0.95, 300)) == [None] * 4
    assert feed(Detector(), (NONE, 0.99, 0), (NONE, 0.99, 100)) == [None] * 2


def test_cooldown_ignores_everything_and_only_a_later_none_rearms():
    d = Detector()
    feed(d, (G, 0.95, 0), (G, 0.95, 100))  # fires at 100 ms, the cooldown ends at 700 ms
    assert feed(d, (NONE, 0.95, 400), (H, 0.95, 700), (H, 0.95, 800)) == [None] * 3
    assert feed(d, (NONE, 0.9, 900), (H, 0.95, 1000), (H, 0.95, 1100)) == [None, None, H]


def probabilities(*classes):
    p = np.full((len(classes), 6), 0.01, dtype=np.float32)
    p[np.arange(len(classes)), list(classes)] = 0.95
    return p


def test_fires_in_run_uses_window_times():
    # Windows are 4 frames (121 ms) apart. After a fire, "none" must come after 600 ms to re-arm.
    assert fires_in_run(probabilities(G, G)) == [G]
    assert fires_in_run(probabilities(G)) == []
    assert fires_in_run(probabilities(G, G, NONE, H, H)) == [G]  # that "none" is inside the cooldown
    assert fires_in_run(probabilities(G, G, NONE, NONE, NONE, NONE, NONE, H, H)) == [G, H]


def test_window_starts_match_the_app():
    assert list(window_starts(32)) == [0]
    assert list(window_starts(35)) == [0]
    assert list(window_starts(45)) == [0, 4, 8, 12]


def test_summarize_gives_the_three_rates():
    runs = [{"frames": 45, "windows": 4, "fired": [G]}, {"frames": 32, "windows": 1, "fired": []}]
    s = summarize(runs)
    assert (s["runs"], s["windows"], s["fires"]) == (2, 5, 1)
    assert s["by_class"][G] == 1
    assert s["per_min_classified"] == pytest.approx(per_minute(1, 20))
    assert s["per_min_can_fire"] == pytest.approx(per_minute(1, 12))
    assert s["per_min_stream"] == pytest.approx(per_minute(1, 77))
    assert per_minute(1, 33 * 60) == pytest.approx(1.0)
