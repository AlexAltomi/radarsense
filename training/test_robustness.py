"""The robustness script must cut windows like training does and must never load the test users by accident."""
import numpy as np
import pytest
import robustness
from robustness import ANOMALIES, recording_windows, select_members, summarize

from radarsense_dsp.io import ALLOW_TEST_ENV, Member
from radarsense_dsp.windows import WINDOW, window_classes


def member(user: int, anomaly: str | None) -> Member:
    suffix = f"_{anomaly}" if anomaly else ""
    return Member(f"fulldataset/user{user}_e1{suffix}.npz", user, 1, anomaly)


def targets_row(label: int, s: int, length: int) -> np.ndarray:
    row = np.zeros(100, dtype=np.int32)
    row[s : s + length] = label
    return row


def test_windows_follow_the_training_rule():
    row = targets_row(2, 40, 8)
    frames = np.random.default_rng(0).random((100, 3, 32, 32)).astype(np.float16)
    x, y = recording_windows(frames, row)
    expected = window_classes(row)
    assert x.shape == (len(expected), WINDOW, 3, 32, 32)
    assert y.tolist() == [c for _, c in expected]
    # Window k is the slice of frames that starts at its start frame.
    first_start = expected[0][0]
    assert np.array_equal(x[0], frames[first_start : first_start + WINDOW])
    assert set(y.tolist()) == {0, 2}  # label 2 is class 2, and the rest is background


def test_recording_without_one_span_is_skipped():
    frames = np.zeros((100, 3, 32, 32), dtype=np.float16)
    two_spans = targets_row(1, 10, 8)
    two_spans[60:68] = 2
    assert recording_windows(frames, two_spans) is None
    assert recording_windows(frames, np.zeros(100, dtype=np.int32)) is None


def test_only_anomalous_members_of_the_asked_users_are_chosen():
    members = [member(1, None), member(1, "fast"), member(2, "slow"), member(9, "wrist")]
    chosen = select_members(members, [1, 2])
    assert [m.name for m in chosen] == ["fulldataset/user1_e1_fast.npz", "fulldataset/user2_e1_slow.npz"]


def test_test_users_are_refused_without_the_env_variable(monkeypatch):
    monkeypatch.delenv(ALLOW_TEST_ENV, raising=False)
    members = [member(10, "fast"), member(12, "slow"), member(1, "fast")]
    with pytest.raises(PermissionError, match="test users"):
        select_members(members, [10, 12])
    with pytest.raises(PermissionError):
        select_members(members, [1, 10])
    monkeypatch.setenv(ALLOW_TEST_ENV, "0")
    with pytest.raises(PermissionError):
        select_members(members, [12])


def test_test_users_are_allowed_with_the_env_variable(monkeypatch):
    monkeypatch.setenv(ALLOW_TEST_ENV, "1")
    chosen = select_members([member(10, "fast"), member(12, "slow")], [10, 12])
    assert len(chosen) == 2


def result(m: Member, y, pred, recordings=10, skipped=0) -> dict:
    return {"member": m, "recordings": recordings, "skipped": skipped, "y": np.array(y), "pred": np.array(pred)}


def test_summary_groups_by_anomaly_and_counts_windows():
    results = [
        result(member(1, "fast"), [0, 1, 2, 2], [0, 1, 2, 3], skipped=1),
        result(member(2, "fast"), [0, 0], [0, 0]),
        result(member(1, "slow"), [3, 3], [3, 3]),
    ]
    s = summarize(results)
    assert set(s) == {"fast", "slow", "all"}
    assert s["fast"]["windows"] == 6 and s["fast"]["skipped"] == 1 and s["fast"]["recordings"] == 20
    assert s["fast"]["accuracy"] == pytest.approx(5 / 6)
    assert s["slow"]["accuracy"] == 1.0
    assert s["all"]["windows"] == 8
    assert "wrist" not in s and set(ANOMALIES) == {"fast", "slow", "wrist"}


def test_the_final_run_is_refused_without_a_freeze(tmp_path, monkeypatch):
    import freeze

    monkeypatch.setattr(freeze, "FREEZE", tmp_path / "freeze.json")
    monkeypatch.setenv("RADARSENSE_ALLOW_TEST", "1")
    with pytest.raises(SystemExit, match="Not frozen"):
        robustness.main(["--final", "--out", str(tmp_path / "out.md")])
