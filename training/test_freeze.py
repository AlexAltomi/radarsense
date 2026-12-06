"""The freeze must name the exact model, code and detector settings, and the final evaluation must refuse a changed state."""
import json
from datetime import UTC, datetime
from pathlib import Path

import freeze
import pytest

KOTLIN = """
object Defaults {
    const val NONE = 0
    const val DEFAULT_THRESHOLD = 0.8f
    const val DEFAULT_COOLDOWN_NANOS = 600_000_000L // 600 ms
}
"""
WINDOWS = "WINDOW = 32\nSTRIDE = 4\n"
NOW = datetime(2026, 12, 28, 9, 0, tzinfo=UTC)


def write(path: Path, content: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode())


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    write(root / freeze.DETECTOR_SOURCE, KOTLIN)
    write(root / freeze.WINDOWS_SOURCE, WINDOWS)
    write(root / "dsp/radarsense_dsp/frames.py", "# frames")
    write(root / "dsp/radarsense_dsp/constants.json", "{}")
    for name in ("training/model.py", "training/splits.json", "backend/replay/replay/codec.py"):
        write(root / name, name)
    model_dir = root / "data" / "models" / "cnn-v1-e12"
    for name in freeze.MODEL_FILES:
        write(model_dir / name, f"bytes of {name}")
    write(model_dir / freeze.CARD_NAME, json.dumps({"version": "cnn-v1-e12"}))
    write(model_dir / freeze.INT8_KIND_NAME, "weight-only INT8\n")
    checkpoint = root / "training/checkpoints/cnn-v1-e12/best.pt"
    write(checkpoint, "bytes of best.pt")
    state = {"dirty": False}
    monkeypatch.setattr(freeze, "git_state", lambda _root: ("abc123", state["dirty"]))
    monkeypatch.setattr(freeze, "FREEZE", root / "training/results/freeze.json")
    return root, model_dir, checkpoint, state


def make(repo_parts):
    root, model_dir, checkpoint, _ = repo_parts
    return freeze.build_freeze(root, model_dir, checkpoint, now=NOW)


def test_the_freeze_records_commit_model_files_detector_and_sources(repo):
    record = make(repo)
    assert record["git_commit"] == "abc123" and record["model_version"] == "cnn-v1-e12"
    assert record["frozen_at_utc"] == "2026-12-28T09:00:00Z"
    assert record["model_dir"] == "data/models/cnn-v1-e12" and record["int8_kind"] == "weight-only INT8"
    assert set(record["model_files"]) == set(freeze.MODEL_FILES)
    assert record["detector"] == {"threshold": 0.8, "cooldown_ms": 600, "window_frames": 32, "stride_frames": 4}
    assert "dsp/radarsense_dsp/frames.py" in record["sources"] and "training/splits.json" in record["sources"]


def test_an_unchanged_state_holds(repo):
    root, model_dir, checkpoint, _ = repo
    record = make(repo)
    assert freeze.compare(root, record, model_dir=model_dir, checkpoint=checkpoint) == []


def test_a_changed_source_file_is_named(repo):
    root, *_ = repo
    record = make(repo)
    write(root / "dsp/radarsense_dsp/frames.py", "# frames, edited")
    assert freeze.compare(root, record) == ["dsp/radarsense_dsp/frames.py changed since the freeze."]


def test_a_new_dsp_file_after_the_freeze_is_noticed(repo):
    root, *_ = repo
    record = make(repo)
    write(root / "dsp/radarsense_dsp/extra.py", "# new")
    assert freeze.compare(root, record) == ["dsp/radarsense_dsp/extra.py changed since the freeze."]


def test_a_changed_detector_threshold_is_noticed(repo):
    root, *_ = repo
    record = make(repo)
    write(root / freeze.DETECTOR_SOURCE, KOTLIN.replace("0.8f", "0.9f"))
    problems = freeze.compare(root, record)
    assert "The detector settings changed since the freeze." in problems


def test_a_changed_model_file_is_named(repo):
    root, model_dir, *_ = repo
    record = make(repo)
    write(model_dir / "model_int8.tflite", "another model")
    assert freeze.compare(root, record, model_dir=model_dir) == ["model_int8.tflite changed since the freeze."]


def test_another_checkpoint_is_not_the_frozen_one(repo):
    root, _, checkpoint, _ = repo
    record = make(repo)
    write(checkpoint, "retrained")
    assert freeze.compare(root, record, checkpoint=checkpoint) == [f"The checkpoint {checkpoint} is not the frozen best.pt."]


def test_uncommitted_changes_break_the_freeze_and_stop_a_new_one(repo):
    root, model_dir, checkpoint, state = repo
    record = make(repo)
    state["dirty"] = True
    assert "uncommitted" in freeze.compare(root, record)[0]
    with pytest.raises(freeze.FreezeError, match="uncommitted"):
        freeze.build_freeze(root, model_dir, checkpoint)


def test_detector_settings_that_differ_from_the_specification_are_refused(repo):
    root, model_dir, checkpoint, _ = repo
    write(root / freeze.DETECTOR_SOURCE, KOTLIN.replace("600_000_000L", "500_000_000L"))
    with pytest.raises(freeze.FreezeError, match="specification"):
        freeze.build_freeze(root, model_dir, checkpoint)


def test_a_checkpoint_that_is_not_the_exported_one_is_refused(repo):
    root, model_dir, checkpoint, _ = repo
    write(checkpoint, "a different training run")
    with pytest.raises(freeze.FreezeError, match="different files"):
        freeze.build_freeze(root, model_dir, checkpoint)


def test_a_missing_model_file_is_refused(repo):
    root, model_dir, checkpoint, _ = repo
    (model_dir / "model_int8.tflite").unlink()
    with pytest.raises(freeze.FreezeError, match="model_int8.tflite"):
        freeze.build_freeze(root, model_dir, checkpoint)


def test_nothing_can_be_frozen_after_the_final_evaluation_exists(repo):
    root, model_dir, checkpoint, _ = repo
    write(root / "training/results/robustness-test-users.md", "final")
    with pytest.raises(freeze.FreezeError, match="already exists"):
        freeze.build_freeze(root, model_dir, checkpoint)


def test_require_frozen_refuses_without_a_freeze_file(repo):
    root, _, checkpoint, _ = repo
    with pytest.raises(SystemExit, match="Not frozen"):
        freeze.require_frozen(checkpoint, root)


def test_require_frozen_returns_the_record_when_it_holds_and_refuses_when_it_does_not(repo):
    root, _, checkpoint, _ = repo
    record = make(repo)
    write(freeze.FREEZE, json.dumps(record))
    assert freeze.require_frozen(checkpoint, root)["git_commit"] == "abc123"
    write(root / "training/splits.json", "edited")
    with pytest.raises(SystemExit, match=r"splits\.json changed"):
        freeze.require_frozen(checkpoint, root)


def test_the_real_repository_has_the_settings_the_freeze_expects():
    """The patterns must still find the detector and window settings in the real code."""
    assert freeze.detector_settings(freeze.ROOT) == freeze.SPEC
    assert "training/model.py" in freeze.source_hashes(freeze.ROOT)
