"""The app's user dropdown must list exactly the users that the replay server may play, and no test user.

The Android code keeps its own copy of the split (it cannot read training/splits.json), so this test compares the
two. A test user in the dropdown would let someone replay it before the one-time test run of Week 11.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "android/app/src/main/java/com/radarsense/app/domain/ReplayChoices.kt"
SPLITS = json.loads((ROOT / "training/splits.json").read_text(encoding="utf-8"))


def _numbers(split: str) -> list[int]:
    return sorted(int(name.removeprefix("user")) for name in SPLITS[split])


def _kotlin_list(name: str) -> list[int]:
    match = re.search(rf"{name}\s*:\s*List<Int>\s*=\s*listOf\(([\d,\s]+)\)", SOURCE.read_text(encoding="utf-8"))
    assert match, f"{name} not found in {SOURCE.name}"
    return sorted(int(n) for n in match.group(1).split(","))


def test_training_users_match_the_frozen_split():
    assert _kotlin_list("TRAINING_USERS") == _numbers("train")


def test_validation_users_match_the_frozen_split():
    assert _kotlin_list("VALIDATION_USERS") == _numbers("val")


def test_no_test_user_is_offered():
    offered = set(_kotlin_list("TRAINING_USERS")) | set(_kotlin_list("VALIDATION_USERS"))
    assert offered.isdisjoint(_numbers("test"))
