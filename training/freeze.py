"""Freeze the model and the detector settings before the one-time test evaluation (Week 11).

The test users user10 and user12 are evaluated once. Before that, everything that decides the result is pinned in
training/results/freeze.json: the checkpoint and the exported model files (sha256), the detector settings, the split,
the DSP code and constants, and the git commit. The final evaluation refuses to run when anything has changed since.

Run from the repository root, with the repository's virtual environment:

  .venv\\Scripts\\python.exe training\\freeze.py write --model-dir data\\models\\cnn-v1-e12
  .venv\\Scripts\\python.exe training\\freeze.py check

`write` needs a clean working tree (no uncommitted changes to tracked files), so every number carries a real commit.
It can be repeated until the first final result file exists; after that it refuses. Commit freeze.json afterwards.
This module uses only the standard library.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FREEZE = ROOT / "training" / "results" / "freeze.json"
CHECKPOINT = ROOT / "training" / "checkpoints" / "cnn-v1-e12" / "best.pt"

MODEL_FILES = ("best.pt", "model_fp32.tflite", "model_int8.tflite", "model_fp16.tflite")
CARD_NAME = "model_card.json"
INT8_KIND_NAME = "int8_kind.txt"
SOURCE_GLOBS = ("dsp/radarsense_dsp/*.py", "dsp/radarsense_dsp/constants.json")
SOURCE_FILES = (
    "training/model.py",
    "training/splits.json",
    "backend/replay/replay/codec.py",
    "android/app/src/main/java/com/radarsense/app/domain/GestureDetector.kt",
)
FINAL_OUTPUTS = ("training/results/robustness-test-users.md", "training/results/test-eval.md")
DETECTOR_SOURCE = "android/app/src/main/java/com/radarsense/app/domain/GestureDetector.kt"
WINDOWS_SOURCE = "dsp/radarsense_dsp/windows.py"

# The specification in docs/project-rules.md. A freeze with other settings is refused.
SPEC = {"threshold": 0.8, "cooldown_ms": 600, "window_frames": 32, "stride_frames": 4}


class FreezeError(Exception):
    """The freeze could not be written or does not hold. The message says why."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_state(root: Path) -> tuple[str, bool]:
    """Return (HEAD commit, whether tracked files have uncommitted changes)."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))


def _number(text: str, pattern: str, what: str) -> str:
    m = re.search(pattern, text, re.MULTILINE)
    if m is None:
        raise FreezeError(f"Cannot find {what} in the source. Update the pattern in freeze.py.")
    return m.group(1)


def detector_settings(root: Path) -> dict:
    """Read the detector and window settings from the code that the app and the model really use."""
    kotlin = (root / DETECTOR_SOURCE).read_text(encoding="utf-8")
    windows = (root / WINDOWS_SOURCE).read_text(encoding="utf-8")
    nanos = int(_number(kotlin, r"DEFAULT_COOLDOWN_NANOS\s*=\s*([0-9_]+)L", "DEFAULT_COOLDOWN_NANOS").replace("_", ""))
    return {
        "threshold": float(_number(kotlin, r"DEFAULT_THRESHOLD\s*=\s*([0-9.]+)f", "DEFAULT_THRESHOLD")),
        "cooldown_ms": nanos // 1_000_000,
        "window_frames": int(_number(windows, r"^WINDOW\b[^=\n]*=\s*(\d+)", "WINDOW")),
        "stride_frames": int(_number(windows, r"^STRIDE\b[^=\n]*=\s*(\d+)", "STRIDE")),
    }


def source_hashes(root: Path) -> dict[str, str]:
    paths = {p for pattern in SOURCE_GLOBS for p in root.glob(pattern)} | {root / f for f in SOURCE_FILES}
    out = {}
    for p in sorted(paths):
        if not p.is_file():
            raise FreezeError(f"The source file {p.relative_to(root).as_posix()} does not exist, so it cannot be frozen.")
        out[p.relative_to(root).as_posix()] = sha256_file(p)
    return out


def model_hashes(model_dir: Path) -> dict[str, dict]:
    out = {}
    for name in MODEL_FILES:
        p = model_dir / name
        if not p.is_file():
            raise FreezeError(f"{p} does not exist, so the model cannot be frozen.")
        out[name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    return out


def final_outputs_present(root: Path) -> list[str]:
    return [f for f in FINAL_OUTPUTS if (root / f).exists()]


def build_freeze(root: Path, model_dir: Path, checkpoint: Path, now: datetime | None = None) -> dict:
    """Collect everything to pin. Raises FreezeError when the state is not fit to freeze."""
    done = final_outputs_present(root)
    if done:
        raise FreezeError(f"The final evaluation already exists ({', '.join(done)}). A freeze cannot change after it.")
    commit, dirty = git_state(root)
    if dirty:
        raise FreezeError("Tracked files have uncommitted changes. Commit them first, so the freeze names a real commit.")
    detector = detector_settings(root)
    if detector != SPEC:
        raise FreezeError(f"The detector settings {detector} differ from the specification {SPEC} in docs/project-rules.md.")
    models = model_hashes(model_dir)
    if checkpoint.is_file() and sha256_file(checkpoint) != models["best.pt"]["sha256"]:
        raise FreezeError(f"{checkpoint} and {model_dir / 'best.pt'} are different files. Freeze the checkpoint you exported.")
    card = json.loads((model_dir / CARD_NAME).read_text(encoding="utf-8"))
    kind_file = model_dir / INT8_KIND_NAME
    stamp = (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "frozen_at_utc": stamp,
        "git_commit": commit,
        "model_version": card["version"],
        "model_dir": model_dir.relative_to(root).as_posix() if model_dir.is_relative_to(root) else str(model_dir),
        "model_files": models,
        "int8_kind": kind_file.read_text(encoding="utf-8").strip() if kind_file.is_file() else None,
        "detector": detector,
        "sources": source_hashes(root),
    }


def compare(root: Path, frozen: dict, model_dir: Path | None = None, checkpoint: Path | None = None) -> list[str]:
    """List what differs between the freeze file and the current state. An empty list means the freeze holds."""
    problems = []
    _, dirty = git_state(root)
    if dirty:
        problems.append("Tracked files have uncommitted changes, so the numbers would not carry a clean commit.")
    now = source_hashes(root)
    for name in sorted(set(now) | set(frozen["sources"])):
        if now.get(name) != frozen["sources"].get(name):
            problems.append(f"{name} changed since the freeze.")
    if detector_settings(root) != frozen["detector"]:
        problems.append("The detector settings changed since the freeze.")
    if checkpoint is not None:
        if not checkpoint.is_file():
            problems.append(f"The checkpoint {checkpoint} does not exist.")
        elif sha256_file(checkpoint) != frozen["model_files"]["best.pt"]["sha256"]:
            problems.append(f"The checkpoint {checkpoint} is not the frozen best.pt.")
    if model_dir is not None:
        for name, want in frozen["model_files"].items():
            p = model_dir / name
            if not p.is_file():
                problems.append(f"{p} does not exist.")
            elif sha256_file(p) != want["sha256"]:
                problems.append(f"{name} changed since the freeze.")
    return problems


def load_freeze(path: Path) -> dict:
    if not path.is_file():
        raise FreezeError(
            f"{path} does not exist. Run: .venv\\Scripts\\python.exe training\\freeze.py write --model-dir <model folder>"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def require_frozen(checkpoint: Path, root: Path | None = None) -> dict:
    """For the final evaluation: stop with a clear message unless the freeze holds. Returns the freeze record."""
    root = root or ROOT
    try:
        frozen = load_freeze(FREEZE)
        problems = compare(root, frozen, checkpoint=checkpoint)
    except FreezeError as e:
        raise SystemExit(f"Not frozen: {e}") from e
    if problems:
        raise SystemExit("Not frozen, the final evaluation is refused:\n- " + "\n- ".join(problems))
    return frozen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    w = sub.add_parser("write", help="pin the current model, settings and code in freeze.json")
    w.add_argument("--model-dir", type=Path, required=True, help="the exported model folder, data/models/<version>")
    w.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    c = sub.add_parser("check", help="compare the current state with freeze.json")
    c.add_argument("--model-dir", type=Path, help="default: the folder recorded in freeze.json")
    args = ap.parse_args(argv)
    try:
        if args.command == "write":
            record = build_freeze(ROOT, args.model_dir.resolve(), args.checkpoint)
            FREEZE.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            print(f"Froze model {record['model_version']} at commit {record['git_commit']}.")
            print(f"Wrote {FREEZE.relative_to(ROOT)}. Commit it, then run the final evaluation once.")
            return 0
        frozen = load_freeze(FREEZE)
        model_dir = (args.model_dir or ROOT / frozen["model_dir"]).resolve()
        problems = compare(ROOT, frozen, model_dir=model_dir, checkpoint=CHECKPOINT)
    except FreezeError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    if problems:
        print("NOT FROZEN:\n- " + "\n- ".join(problems), file=sys.stderr)
        return 1
    print(f"FROZEN: model {frozen['model_version']}, frozen at commit {frozen['git_commit']} on {frozen['frozen_at_utc']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
