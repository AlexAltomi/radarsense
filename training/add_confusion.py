"""Add the confusion matrix of each model to an existing model card, without exporting anything again.

Usage: python training/add_confusion.py --dir data/models/cnn-v1-e12

It reads golden.npz (the true classes and the logits of every model on the validation windows, saved by
export_check.py) and model_card.json, adds `confusion` to each model under validation.models, and writes the
card back. Only the validation users user3 and user5 are involved. The model files are not touched.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from export_common import (
    CARD_NAME,
    EVAL_USERS,
    GOLDEN_NAME,
    ROOT,
    accuracy,
    confusion_matrix,
    write_json,
)


def add_confusion(card: dict, classes: np.ndarray, logits: dict[str, np.ndarray]) -> dict:
    """Add `confusion` to the models of the card that have logits. Refuses a card that is not a validation-only card."""
    validation = card.get("validation", {})
    if validation.get("users") != list(EVAL_USERS):
        raise PermissionError(f"The card is not for the validation users {list(EVAL_USERS)}: {validation.get('users')}.")
    if any(v is not None for k, v in card.get("test", {}).items() if k in ("macro_f1", "accuracy")):
        raise PermissionError("The card already has test results; this script is for a card made before Week 11.")
    for name, model in validation.get("models", {}).items():
        if name not in logits:
            continue
        pred = logits[name].argmax(axis=1)
        if abs(accuracy(classes, pred) - model["accuracy"]) > 1e-9:
            raise ValueError(f"The logits of {name} do not give the accuracy in the card. Wrong golden file?")
        model["confusion"] = confusion_matrix(classes, pred)
    return card


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "data" / "models" / "cnn-v1-e12")
    args = ap.parse_args(argv)
    card_path = args.dir / CARD_NAME
    card = json.loads(card_path.read_text(encoding="utf-8"))
    with np.load(args.dir / GOLDEN_NAME) as z:
        classes = z["classes"].astype(int)
        logits = {k.removeprefix("logits_"): z[k] for k in z.files if k.startswith("logits_")}
    write_json(card_path, add_confusion(card, classes, logits))
    print(f"Added the confusion matrix of {sorted(logits)} to {card_path}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
