"""The final evaluation must pick the right members, line up windows with their classes, and refuse to run twice or unfrozen."""
from contextlib import contextmanager

import final_eval
import freeze
import numpy as np
import pytest

from radarsense_dsp.io import ALLOW_TEST_ENV, Member
from radarsense_dsp.windows import CLASS_NAMES, window_classes

MEMBERS = [
    Member("fulldataset/user3_e1.npz", 3, 1, None),
    Member("fulldataset/user10_e1.npz", 10, 1, None),
    Member("fulldataset/user10_e1_fast.npz", 10, 1, "fast"),
    Member("fulldataset/user12_e1.npz", 12, 1, None),
    Member("fulldataset/user12_e1_wrist.npz", 12, 1, "wrist"),
]


def row(label: int = 2, start: int = 40, length: int = 8) -> np.ndarray:
    r = np.zeros(100, dtype=np.int32)
    r[start : start + length] = label
    return r


def test_only_nominal_members_of_the_given_users_are_selected(monkeypatch):
    monkeypatch.setenv(ALLOW_TEST_ENV, "1")
    chosen = final_eval.select_nominal(MEMBERS, [10, 12])
    assert [m.name for m in chosen] == ["fulldataset/user10_e1.npz", "fulldataset/user12_e1.npz"]


def test_test_users_are_refused_without_the_allow_variable(monkeypatch):
    monkeypatch.delenv(ALLOW_TEST_ENV, raising=False)
    with pytest.raises(PermissionError, match="test users"):
        final_eval.select_nominal(MEMBERS, [10])
    assert [m.user for m in final_eval.select_nominal(MEMBERS, [3])] == [3]  # validation users are always allowed


def test_a_recording_without_one_gesture_span_is_skipped():
    frames = np.zeros((100, 3, 32, 32), dtype=np.float32)
    assert final_eval.recording_windows(frames, np.zeros(100, dtype=np.int32)) is None


def test_collect_lines_up_windows_classes_and_users(monkeypatch):
    targets = np.stack([row(2), row(3, 30), np.zeros(100, dtype=np.int32)])  # the last one has no gesture: skipped

    @contextmanager
    def fake_open(_zip, _member):
        yield targets, iter(np.zeros((3, 100, 3, 32, 64), dtype=np.float32))

    monkeypatch.setattr(final_eval, "open_recordings", fake_open)
    monkeypatch.setattr(final_eval, "process_frames", lambda *_a: np.zeros((100, 3, 32, 32), dtype=np.float32))
    seen = []

    def classify(x):
        seen.append(x.shape)
        return {"fp32": np.zeros((len(x), 6), dtype=np.float32)}

    data = final_eval.collect("zip", [MEMBERS[0]], classify)
    expected = [c for t in targets[:2] for _, c in window_classes(t)]
    assert data["y"].tolist() == expected
    assert (data["user"] == 3).all() and data["logits"]["fp32"].shape == (len(expected), 6)
    assert data["recordings"] == 3 and data["skipped"] == 1
    assert all(s[1:] == (32, 3, 32, 32) for s in seen)


def logits_for(pred: np.ndarray) -> np.ndarray:
    out = np.zeros((len(pred), len(CLASS_NAMES)), dtype=np.float32)
    out[np.arange(len(pred)), pred] = 5.0
    return out


def test_evaluate_gives_perfect_scores_per_model_and_per_user():
    y = np.array([0, 1, 2, 3, 4, 5] * 4)
    user = np.array([10] * 12 + [12] * 12)
    lg = logits_for(y)
    result = final_eval.evaluate(y, user, {"pytorch": lg, "fp32": lg, "int8": lg})
    assert result["models"]["fp32"]["macro_f1"] == 1.0 and result["models"]["int8"]["per_user_macro_f1"] == {10: 1.0, 12: 1.0}
    assert result["agreement"]["fp32_vs_int8"] == 1.0 and result["windows"] == 24
    assert result["verdict"]["fp32_meets_target"] and result["verdict"]["int8_within_limit"]


def test_a_weak_model_does_not_meet_the_target_and_a_big_int8_drop_is_flagged():
    y = np.array([0, 1, 2, 3, 4, 5] * 10)
    good, bad = logits_for(y), logits_for((y + 1) % 6)
    user = np.full(len(y), 10)
    weak = final_eval.evaluate(y, user, {"pytorch": bad, "fp32": bad, "int8": bad})
    assert not weak["verdict"]["fp32_meets_target"]
    drop = final_eval.evaluate(y, user, {"pytorch": good, "fp32": good, "int8": bad})
    assert not drop["verdict"]["int8_within_limit"] and drop["verdict"]["int8_drop_points"] == pytest.approx(100.0)


def test_the_report_states_met_or_not_met_and_labels_a_dry_run():
    y = np.array([0, 1, 2, 3, 4, 5] * 4)
    user = np.full(len(y), 3)
    lg = logits_for(y)
    result = final_eval.evaluate(y, user, {"pytorch": lg, "fp32": lg, "int8": lg})
    data = {"recordings": 4, "skipped": 0}
    sizes = {"pytorch": 270_895, "fp32": 269_544, "int8": 79_256}
    text = final_eval.report(result, data, ["header line"], sizes, dry_run=True)
    assert "DRY RUN" in text and "target is MET" in text and "weight-only" in text and "header line" in text
    assert "Confusion matrix, int8" in text and "user3" in text


def test_the_real_run_refuses_without_the_allow_variable(monkeypatch, tmp_path):
    monkeypatch.delenv(ALLOW_TEST_ENV, raising=False)
    with pytest.raises(SystemExit, match=ALLOW_TEST_ENV):
        final_eval.main(["--out", str(tmp_path / "out.md")])


def test_the_real_run_never_overwrites_an_existing_result(monkeypatch, tmp_path):
    monkeypatch.setenv(ALLOW_TEST_ENV, "1")
    out = tmp_path / "test-eval.md"
    out.write_text("the one result", encoding="utf-8")
    with pytest.raises(SystemExit, match="evaluated once"):
        final_eval.main(["--out", str(out)])
    assert out.read_text(encoding="utf-8") == "the one result"


def test_the_real_run_refuses_without_a_freeze(monkeypatch, tmp_path):
    monkeypatch.setenv(ALLOW_TEST_ENV, "1")
    monkeypatch.setattr(freeze, "FREEZE", tmp_path / "freeze.json")
    with pytest.raises(SystemExit, match="Not frozen"):
        final_eval.main(["--out", str(tmp_path / "out.md")])
    assert not (tmp_path / "out.md").exists()


def test_the_real_run_refuses_max_recordings(monkeypatch, tmp_path):
    monkeypatch.setenv(ALLOW_TEST_ENV, "1")
    with pytest.raises(SystemExit, match="every recording"):
        final_eval.main(["--max-recordings", "5", "--out", str(tmp_path / "out.md")])
