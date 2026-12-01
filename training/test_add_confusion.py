"""Tests for add_confusion.py: the confusion matrix is added to an existing model card from the saved logits."""
import copy

import add_confusion as ac
import numpy as np
import pytest

Y = np.array([0, 0, 1, 2, 3, 4, 5, 5])
FP32 = np.eye(6)[[0, 1, 1, 2, 3, 4, 5, 4]]  # two windows wrong
CARD = {
    "validation": {
        "users": ["user3", "user5"],
        "models": {"fp32": {"accuracy": 0.75, "macro_f1": 0.7, "recall": [0.5, 1, 1, 1, 1, 0.5]}},
    },
    "test": {"macro_f1": None, "accuracy": None},
}


def test_the_matrix_is_added_to_every_model_with_logits():
    card = ac.add_confusion(copy.deepcopy(CARD), Y, {"fp32": FP32})
    cm = card["validation"]["models"]["fp32"]["confusion"]
    assert cm[0] == [1, 1, 0, 0, 0, 0] and cm[5] == [0, 0, 0, 0, 1, 1]
    assert sum(map(sum, cm)) == len(Y)
    assert card["validation"]["models"]["fp32"]["accuracy"] == 0.75  # nothing else changed


def test_a_card_that_does_not_match_the_logits_is_refused():
    wrong = copy.deepcopy(CARD)
    wrong["validation"]["models"]["fp32"]["accuracy"] = 0.9
    with pytest.raises(ValueError, match="fp32"):
        ac.add_confusion(wrong, Y, {"fp32": FP32})


def test_a_card_with_other_users_is_refused():
    other = copy.deepcopy(CARD)
    other["validation"]["users"] = ["user3", "user10"]
    with pytest.raises(PermissionError):
        ac.add_confusion(other, Y, {"fp32": FP32})


def test_a_card_with_test_results_is_refused():
    tested = copy.deepcopy(CARD)
    tested["test"]["macro_f1"] = 0.9
    with pytest.raises(PermissionError):
        ac.add_confusion(tested, Y, {"fp32": FP32})
