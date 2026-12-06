"""Measure how the chosen model copes with fast, slow and wrist gestures (the anomalous recordings).

Usage:
  python training/robustness.py [--checkpoint FILE] [--users user1,user2] [--max-recordings N] [--out FILE]
  python training/robustness.py --final            (Week 11 only, see below)

The anomalous recordings are not in the processed cache, so this script streams each member from the zip, turns every
recording into 3x32x32 frames with the same DSP and constants as the cache, cuts the same 32-frame windows with the
same rule as training (see docs/project-rules.md, "Training windows") and classifies them with the PyTorch checkpoint.
Nothing is written to the cache and no recording is kept in memory after it has been classified.

Two kinds of run exist, and they must not be mixed up in the report:

  Default run     The train users' anomalous files. This is the SECONDARY number. The model never saw these
                  recordings (training uses nominal files only), but it did see these users' nominal gestures. The
                  test users are not loaded, and the report says so.
  --final run     The anomalous files of the test users user10 and user12. This is the HEADLINE number. It is refused
                  unless the environment variable RADARSENSE_ALLOW_TEST=1 is set, and it is run once, in Week 11,
                  with the final model and detector settings. Setting that variable is a deliberate step by the owner.

A recording that has no single contiguous gesture span is skipped and counted in the report, because the window rule
needs exactly one span. The span length of anomalous files is read from their targets and never assumed.
"""
import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dsp"))
sys.path.insert(0, str(ROOT / "training"))

from baseline import cls_label, evaluate
from build_cache import build_commit
from freeze import require_frozen
from model import MODEL_NAME, GestureCNN

from radarsense_dsp.cache import load_constants
from radarsense_dsp.frames import process_frames
from radarsense_dsp.io import (
    ALLOW_TEST_ENV,
    TEST_USERS,
    Member,
    list_members,
    open_recordings,
)
from radarsense_dsp.windows import (
    CLASS_NAMES,
    N_CLASSES,
    WINDOW,
    load_splits,
    window_classes,
)

ZIP = ROOT / "data" / "radar_dataset.zip"
SPLITS = ROOT / "training" / "splits.json"
CHECKPOINT = ROOT / "training" / "checkpoints" / "cnn-v1-e12" / "best.pt"
OUT_SECONDARY = ROOT / "training" / "results" / "robustness-train-users.md"
OUT_FINAL = ROOT / "training" / "results" / "robustness-test-users.md"
ANOMALIES = ("fast", "slow", "wrist")
BATCH = 256


def recording_windows(frames: np.ndarray, targets_row: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Cut the labelled windows out of one processed recording.

    `frames` has shape (100, 3, 32, 32) and `targets_row` has shape (100,). Returns the windows with shape
    (k, 32, 3, 32, 32) and their classes with shape (k,), or None when the recording has no single contiguous gesture
    span (it is then skipped by the caller). Excluded windows are left out, as in training.
    """
    try:
        starts = window_classes(targets_row)
    except ValueError:
        return None
    if not starts:
        return np.empty((0, WINDOW, *frames.shape[1:]), dtype=frames.dtype), np.empty(0, dtype=np.int64)
    x = np.stack([frames[w : w + WINDOW] for w, _ in starts])
    y = np.array([c for _, c in starts], dtype=np.int64)
    return x, y


def select_members(members: list[Member], users: list[int], anomalies: tuple[str, ...] = ANOMALIES) -> list[Member]:
    """Return the anomalous members of the given users, sorted by name. Test users need RADARSENSE_ALLOW_TEST=1."""
    locked = sorted(set(users) & TEST_USERS)
    if locked and os.environ.get(ALLOW_TEST_ENV) != "1":
        raise PermissionError(
            f"The users {locked} are test users and may not be loaded before Week 11. "
            f"Set {ALLOW_TEST_ENV}=1 only for the one final evaluation."
        )
    chosen = [m for m in members if m.anomaly in anomalies and m.user in users]
    return sorted(chosen, key=lambda m: m.name)


@torch.no_grad()
def classify(model: torch.nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    """Return the predicted class of every window in x (shape (k, 32, 3, 32, 32), any float type)."""
    out = model(torch.from_numpy(np.ascontiguousarray(x)).to(device).float())
    return out.argmax(dim=1).cpu().numpy()


def run_member(
    zip_path: Path, member: Member, constants, model: torch.nn.Module, device: torch.device, max_recordings: int
) -> dict:
    """Classify the windows of one anomalous member. Returns the true and predicted classes and the skip counts."""
    ys: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    pending: list[np.ndarray] = []
    pending_y: list[np.ndarray] = []
    seen = skipped = 0

    def flush() -> None:
        if not pending:
            return
        preds.append(classify(model, np.concatenate(pending), device))
        ys.append(np.concatenate(pending_y))
        pending.clear()
        pending_y.clear()

    with open_recordings(zip_path, member) as (targets, recordings):
        for i, rec in enumerate(recordings):
            if max_recordings and i >= max_recordings:
                break
            seen += 1
            frames = process_frames(rec, constants.db_min, constants.db_max, constants.pair_a, constants.pair_b)
            if not np.isfinite(frames).all():
                raise FloatingPointError(f"The processed frames of {member.name} contain NaN or infinite values.")
            cut = recording_windows(frames, targets[i])
            if cut is None:
                skipped += 1
                continue
            pending.append(cut[0])
            pending_y.append(cut[1])
            if sum(len(p) for p in pending) >= BATCH:
                flush()
    flush()
    y = np.concatenate(ys) if ys else np.empty(0, dtype=np.int64)
    pred = np.concatenate(preds) if preds else np.empty(0, dtype=np.int64)
    return {"member": member, "recordings": seen, "skipped": skipped, "y": y, "pred": pred}


def summarize(results: list[dict]) -> dict:
    """Group the member results by anomaly type and add an overall row. Each group gets `evaluate` numbers."""
    groups: dict[str, list[dict]] = {a: [r for r in results if r["member"].anomaly == a] for a in ANOMALIES}
    groups["all"] = results
    out = {}
    for name, rs in groups.items():
        if not rs or not sum(len(r["y"]) for r in rs):
            continue
        y = np.concatenate([r["y"] for r in rs])
        pred = np.concatenate([r["pred"] for r in rs])
        out[name] = {
            **evaluate(y, pred),
            "windows": len(y),
            "recordings": sum(r["recordings"] for r in rs),
            "skipped": sum(r["skipped"] for r in rs),
        }
    return out


def report(results: list[dict], summary: dict, header: list[str], final: bool) -> str:
    kind = "HEADLINE number (test users, evaluated once)" if final else "SECONDARY number (train users, not the headline)"
    lines = ["# Robustness: fast, slow and wrist gestures", "", f"This is the {kind}.", "", *header, ""]
    lines += ["## Summary", "", "| Group | Recordings | Skipped | Windows | Accuracy | Macro-F1 |", "|---|---|---|---|---|---|"]
    for name, s in summary.items():
        lines.append(
            f"| {name} | {s['recordings']} | {s['skipped']} | {s['windows']} | {s['accuracy']:.4f} | {s['macro_f1']:.4f} |"
        )
    lines += ["", "The macro-F1 averages over the classes that occur in the group.", "", "## Recall per class", ""]
    lines += ["| Group | " + " | ".join(cls_label(c) for c in range(N_CLASSES)) + " |"]
    lines += ["|---|" + "---|" * N_CLASSES]
    for name, s in summary.items():
        cells = ["n/a" if r is None else f"{r:.3f}" for r in s["recall"]]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Members", "", "| Member | Recordings | Skipped | Windows |", "|---|---|---|---|"]
    for r in results:
        lines.append(f"| {Path(r['member'].name).stem} | {r['recordings']} | {r['skipped']} | {len(r['y'])} |")
    lines += ["", "## Confusion matrix (all groups, rows = true class)", ""]
    cm = summary["all"]["confusion"]
    lines += ["| true \\ predicted | " + " | ".join(CLASS_NAMES) + " |", "|---|" + "---|" * N_CLASSES]
    for c in range(N_CLASSES):
        lines.append(f"| {cls_label(c)} | " + " | ".join(str(int(v)) for v in cm[c]) + " |")
    return "\n".join(lines) + "\n"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--zip", type=Path, default=ZIP)
    ap.add_argument("--users", help="comma-separated users, default: the train users")
    ap.add_argument("--final", action="store_true", help="Week 11 only: the test users user10 and user12")
    ap.add_argument("--max-recordings", type=int, default=0, help="only the first N recordings of each member (0 = all)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    splits = load_splits(SPLITS)
    if args.final and args.users:
        raise SystemExit("--final always uses the test users, so do not pass --users with it.")
    names = splits["test"] if args.final else (args.users.split(",") if args.users else splits["train"])
    users = [int(n.removeprefix("user")) for n in names]
    out = args.out or (OUT_FINAL if args.final else OUT_SECONDARY)
    if args.final and args.max_recordings:
        raise SystemExit("The final run uses every recording, so do not pass --max-recordings with it.")
    if args.final:
        require_frozen(args.checkpoint)  # the test users are evaluated once, only for the frozen model and settings

    try:
        members = select_members(list_members(args.zip), users)
    except PermissionError as e:
        raise SystemExit(str(e)) from e
    if not members:
        raise SystemExit(f"No anomalous members found for {names}.")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ckpt["model"] != MODEL_NAME:
        raise SystemExit(f"The checkpoint holds the model {ckpt['model']}, not {MODEL_NAME}.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GestureCNN().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    constants = load_constants()

    results = []
    for m in members:
        r = run_member(args.zip, m, constants, model, device, args.max_recordings)
        print(f"{Path(m.name).stem}: {r['recordings']} recordings, {r['skipped']} skipped, {len(r['y'])} windows", flush=True)
        results.append(r)
    summary = summarize(results)

    ckpt_name = args.checkpoint.relative_to(ROOT) if args.checkpoint.is_relative_to(ROOT) else args.checkpoint
    ckpt_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    header = [
        f"Commit `{build_commit()}` · constants from commit `{constants.source_commit}`.",
        f"Checkpoint `{ckpt_name}`, sha256 `{ckpt_sha}`, model `{MODEL_NAME}`.",
        f"Users: {', '.join(names)}. Recordings per member: {args.max_recordings or 'all'}.",
        "Windows: 32 frames, stride 4, the training window rule. PyTorch float32 on the DSP output, not the app's uint8 path.",
        "Test users are included." if args.final else "Test users are not loaded.",
    ]
    text = report(results, summary, header, args.final)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
