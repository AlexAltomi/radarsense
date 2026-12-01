"""The numbers the stream check reports."""
import pytest

from replay.check import summarize


def test_even_stream():
    result = summarize(list(range(34)), [i / 33 for i in range(34)])
    assert result["frames"] == 34
    assert result["fps"] == pytest.approx(33.0)
    assert result["missing"] == 0


def test_gap_is_counted():
    assert summarize([0, 1, 4], [0.0, 0.03, 0.12])["missing"] == 2


def test_too_few_frames():
    assert summarize([0], [0.0]) == {"frames": 1, "fps": 0.0, "missing": 0}
