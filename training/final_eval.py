"""The one-time test evaluation: the nominal recordings of the test users user10 and user12 (Week 11).

Run from the repository root with the export environment (it needs torch and ai_edge_litert, not scikit-learn):

  $env:PYTHONPATH = "dsp;backend\\replay;training"
  .venv-export\\Scripts\\python.exe training\\final_eval.py --dry-run
  $env:RADARSENSE_ALLOW_TEST = "1"
  .venv-export\\Scripts\\python.exe training\\final_eval.py

--dry-run runs exactly the same code on the validation users user3 and user5 and writes
training/results/test-eval-dryrun.md. It needs no freeze, never loads a test user, and is not a result. Use it to find
bugs before the real run.

The real run refuses unless all of these hold: RADARSENSE_ALLOW_TEST=1 is set, training/results/freeze.json exists and
still matches the checkpoint, the model files, the detector settings and the code, the working tree is clean, and
training/results/test-eval.md does not exist yet. It writes that file once and never overwrites it.

Every window goes through the uint8 wire round trip first, so the models see what the app sees. The metrics are the
macro-F1 and accuracy over all windows of the training window rule (not a class-balanced draw), for PyTorch, the
FP32 tflite and the INT8 tflite (weight-only INT8, see int8_kind.txt), and for each user separately.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import freeze
import numpy as np
from export_common import (
    FP16_NAME,
    FP32_NAME,
    INT8_NAME,
    MAX_INT8_DROP,
    ROOT,
    accuracy,
    confusion_matrix,
    macro_f1,
    per_class_recall,
    top1_agreement,
    wire_roundtrip,
)

from radarsense_dsp.cache import load_constants
from radarsense_dsp.frames import process_frames
from radarsense_dsp.io import (
    ALLOW_TEST_ENV,
    TEST_USERS,
    Member,
    list_members,
    open_recordings,
)
from radarsense_dsp.windows import CLASS_NAMES, WINDOW, load_splits, window_classes

ZIP = ROOT / "data" / "radar_dataset.zip"
SPLITS = ROOT / "training" / "splits.json"
MODEL_DIR = ROOT / "data" / "models" / "cnn-v1-e12"
OUT_FINAL = ROOT / "training" / "results" / "test-eval.md"
OUT_DRY_RUN = ROOT / "training" / "results" / "test-eval-dryrun.md"
TARGET_MACRO_F1 = 0.894  # Master Plan, row 2: the Week 3 logistic-regression baseline on the validation users
BATCH = 512  # windows classified at once, to limit memory


def recording_windows(frames: np.ndarray, targets_row: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Cut the labelled windows (k, 32, 3, 32, 32) and their classes out of one processed recording.

    Returns None when the recording has no single contiguous gesture span. Excluded windows are left out.
    """
    try:
        starts = window_classes(targets_row)
    except ValueError:
        return None
    if not starts:
        return np.empty((0, WINDOW, *frames.shape[1:]), dtype=frames.dtype), np.empty(0, dtype=np.int64)
    return (
        np.stack([frames[w : w + WINDOW] for w, _ in starts]),
        np.array([c for _, c in starts], dtype=np.int64),
    )


def select_nominal(members: list[Member], users: list[int]) -> list[Member]:
    """The nominal (not fast, slow or wrist) members of the users, sorted by name. Test users need the allow variable."""
    locked = sorted(set(users) & TEST_USERS)
    if locked and os.environ.get(ALLOW_TEST_ENV) != "1":
        raise PermissionError(
            f"The users {locked} are test users and may not be loaded before Week 11. "
            f"Set {ALLOW_TEST_ENV}=1 only for the one final evaluation."
        )
    return sorted((m for m in members if m.anomaly is None and m.user in users), key=lambda m: m.name)


def collect(zip_path: Path, members: list[Member], classify, max_recordings: int = 0) -> dict:
    """Stream the members, classify every window and return y, user and logits per model (arrays over all windows)."""
    constants = load_constants()
    ys: list[np.ndarray] = []
    users: list[np.ndarray] = []
    logits: dict[str, list[np.ndarray]] = {}
    pending: list[np.ndarray] = []
    pending_y: list[np.ndarray] = []
    pending_user: list[np.ndarray] = []
    recordings = skipped = 0

    def flush() -> None:
        if not pending:
            return
        _, x = wire_roundtrip(np.concatenate(pending))
        for name, lg in classify(x).items():
            logits.setdefault(name, []).append(lg)
        ys.append(np.concatenate(pending_y))
        users.append(np.concatenate(pending_user))
        pending.clear()
        pending_y.clear()
        pending_user.clear()

    for m in members:
        with open_recordings(zip_path, m) as (targets, recs):
            for i, rec in enumerate(recs):
                if max_recordings and i >= max_recordings:
                    break
                recordings += 1
                frames = process_frames(rec, constants.db_min, constants.db_max, constants.pair_a, constants.pair_b)
                if not np.isfinite(frames).all():
                    raise FloatingPointError(f"The processed frames of {m.name} contain NaN or infinite values.")
                cut = recording_windows(frames, targets[i])
                if cut is None:
                    skipped += 1
                    continue
                pending.append(cut[0])
                pending_y.append(cut[1])
                pending_user.append(np.full(len(cut[1]), m.user, dtype=np.int64))
                if sum(len(p) for p in pending) >= BATCH:
                    flush()
        print(f"{Path(m.name).stem}: done, {recordings} recordings so far, {skipped} skipped", flush=True)
    flush()
    if not ys:
        raise ValueError("No window was produced. Check the members and the recordings.")
    return {
        "y": np.concatenate(ys),
        "user": np.concatenate(users),
        "logits": {k: np.concatenate(v) for k, v in logits.items()},
        "recordings": recordings,
        "skipped": skipped,
    }


def evaluate(y: np.ndarray, user: np.ndarray, logits: dict[str, np.ndarray]) -> dict:
    """Metrics of every model over all windows and per user, the pairwise top-1 agreement and the verdicts."""
    models = {}
    for name, lg in logits.items():
        pred = lg.argmax(axis=1)
        models[name] = {
            "accuracy": accuracy(y, pred),
            "macro_f1": macro_f1(y, pred),
            "recall": per_class_recall(y, pred),
            "confusion": confusion_matrix(y, pred),
            "per_user_macro_f1": {int(u): macro_f1(y[user == u], pred[user == u]) for u in np.unique(user)},
        }
    pairs = [("pytorch", "fp32"), ("pytorch", "int8"), ("fp32", "int8")]
    agreement = {f"{a}_vs_{b}": top1_agreement(logits[a], logits[b]) for a, b in pairs if a in logits and b in logits}
    f1_fp32, f1_int8 = models["fp32"]["macro_f1"], models["int8"]["macro_f1"]
    return {
        "windows": len(y),
        "windows_per_class": [int((y == c).sum()) for c in range(len(CLASS_NAMES))],
        "models": models,
        "agreement": agreement,
        "verdict": {
            "target_macro_f1": TARGET_MACRO_F1,
            "fp32_meets_target": f1_fp32 > TARGET_MACRO_F1,
            "int8_drop_points": (f1_fp32 - f1_int8) * 100,
            "int8_within_limit": f1_fp32 - f1_int8 <= MAX_INT8_DROP,
        },
    }


def matrix_lines(cm: list[list[int]]) -> list[str]:
    head = "| true \\ predicted | " + " | ".join(CLASS_NAMES) + " |"
    rows = [f"| {CLASS_NAMES[i]} | " + " | ".join(str(v) for v in row) + " |" for i, row in enumerate(cm)]
    return [head, "|" + "---|" * (len(CLASS_NAMES) + 1), *rows]


def report(result: dict, data: dict, header: list[str], sizes: dict[str, int], dry_run: bool) -> str:
    models, v = result["models"], result["verdict"]
    title = "Test evaluation: DRY RUN on validation users, not a result" if dry_run else "Test evaluation (evaluated once)"
    lines = [f"# {title}", "", *header, ""]
    lines += ["## Result", "", "| model | accuracy | macro-F1 | size |", "|---|---|---|---|"]
    for name, m in models.items():
        lines.append(f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {sizes[name] / 1024:.1f} KB |")
    lines += [
        "",
        (
            f"- Target (Master Plan, row 2): macro-F1 above {v['target_macro_f1']}. FP32 tflite: "
            f"{models['fp32']['macro_f1']:.4f}, so the target is {'MET' if v['fp32_meets_target'] else 'NOT MET'}."
        ),
        (
            f"- INT8 (weight-only) is {v['int8_drop_points']:.2f} points below FP32 (limit {MAX_INT8_DROP * 100:.0f}): "
            f"{'within the limit' if v['int8_within_limit'] else 'OVER the limit, float16 is the fallback'}."
        ),
        "- Top-1 agreement: " + ", ".join(f"{k} {a:.4f}" for k, a in result["agreement"].items()) + ".",
        f"- {result['windows']} windows from {data['recordings']} recordings ({data['skipped']} skipped for having no single "
        "gesture span). Windows per class: "
        + ", ".join(f"{n} {c}" for n, c in zip(CLASS_NAMES, result["windows_per_class"], strict=True))
        + ".",
        "",
        "## Macro-F1 per user",
        "",
        "| user | " + " | ".join(models) + " |",
        "|---|" + "---|" * len(models),
    ]
    for u in models["fp32"]["per_user_macro_f1"]:
        lines.append(f"| user{u} | " + " | ".join(f"{m['per_user_macro_f1'][u]:.4f}" for m in models.values()) + " |")
    lines += ["", "## Recall per class", "", "| class | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for c, name in enumerate(CLASS_NAMES):
        cells = [("n/a" if m["recall"][c] is None else f"{m['recall'][c]:.3f}") for m in models.values()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    for name in ("fp32", "int8"):
        lines += ["", f"## Confusion matrix, {name}", "", *matrix_lines(models[name]["confusion"])]
    return "\n".join(lines) + "\n"


def make_classifier(model_dir: Path):
    """Return classify(x) -> {model name: logits} for PyTorch, the FP32 and INT8 tflite, and FP16 when it exists."""
    from export_check import (  # needs torch and ai_edge_litert, so it is imported late
        run_pytorch,
        run_tflite,
    )

    files = {"fp32": model_dir / FP32_NAME, "int8": model_dir / INT8_NAME}
    if (model_dir / FP16_NAME).exists():
        files["fp16"] = model_dir / FP16_NAME

    def classify(x: np.ndarray) -> dict[str, np.ndarray]:
        out = {"pytorch": run_pytorch(model_dir / "best.pt", x)}
        out.update({name: run_tflite(path, x) for name, path in files.items()})
        return out

    return classify


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="the validation users, no freeze, writes test-eval-dryrun.md")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--zip", type=Path, default=ZIP)
    ap.add_argument("--max-recordings", type=int, default=0, help="dry run only: the first N recordings of each member")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    model_dir = args.model_dir.resolve()

    splits = load_splits(SPLITS)
    out = args.out or (OUT_DRY_RUN if args.dry_run else OUT_FINAL)
    commit, dirty = freeze.git_state(ROOT)
    if args.dry_run:
        names = splits["val"]
        frozen = None
    else:
        if args.max_recordings:
            raise SystemExit("The real run uses every recording, so do not pass --max-recordings.")
        if os.environ.get(ALLOW_TEST_ENV) != "1":
            raise SystemExit(f"Set {ALLOW_TEST_ENV}=1 for the one final evaluation of the test users.")
        if out.exists():
            raise SystemExit(f"{out} already exists. The test users are evaluated once, so it is never overwritten.")
        try:
            frozen = freeze.load_freeze(freeze.FREEZE)
            problems = freeze.compare(ROOT, frozen, model_dir=model_dir)
        except freeze.FreezeError as e:
            raise SystemExit(f"Not frozen: {e}") from e
        if problems:
            raise SystemExit("Not frozen, the final evaluation is refused:\n- " + "\n- ".join(problems))
        names = splits["test"]

    users = [int(n.removeprefix("user")) for n in names]
    try:
        members = select_nominal(list_members(args.zip), users)
    except PermissionError as e:
        raise SystemExit(str(e)) from e
    print(f"{'DRY RUN' if args.dry_run else 'FINAL'}: {[Path(m.name).stem for m in members]}", flush=True)

    data = collect(args.zip, members, make_classifier(model_dir), args.max_recordings)
    result = evaluate(data["y"], data["user"], data["logits"])
    files = {"pytorch": "best.pt", "fp32": FP32_NAME, "int8": INT8_NAME, "fp16": FP16_NAME}
    sizes = {k: (model_dir / files[k]).stat().st_size for k in data["logits"]}
    kind_file = model_dir / "int8_kind.txt"
    header = [
        f"Commit `{commit}{'+dirty' if dirty else ''}`; model `{frozen['model_version'] if frozen else model_dir.name}`.",
        f"Freeze: commit `{frozen['git_commit']}`, frozen {frozen['frozen_at_utc']}." if frozen else "No freeze (dry run).",
        f"Users: {', '.join(names)}. Nominal recordings only. Windows: 32 frames, stride 4, the training window rule.",
        "Input: the float32 decode of the uint8 wire frames, as the app sees them.",
        "INT8 file: " + (kind_file.read_text(encoding="utf-8").strip() if kind_file.exists() else "unknown") + ".",
    ]
    text = report(result, data, header, sizes, args.dry_run)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
