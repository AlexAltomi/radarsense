"""Count false triggers offline: the app's model and detector rules over validation-user background.

Every background run of at least one window (see replay.index.usable_background_runs) of every nominal recording of
the validation users is treated as one clip, as the replay server and the app treat it: a window is classified when
32 frames have arrived and then every 4 frames, and the detector starts fresh for each run. Frames go through the
wire format first, so the model sees what the app sees. Test users are never loaded.

The detector here is a copy of android/.../domain/GestureDetector.kt. A change there must be made here too.

Run from the repository root with the export environment:

  $env:PYTHONPATH = "dsp;backend\\replay;training"
  .venv-export\\Scripts\\python.exe training\\false_triggers.py --model data\\models\\cnn-v1-e12\\model_fp16.tflite `
      --version cnn-v1-e12-fp16 --out training\\results\\false-triggers-cnn-v1-e12-fp16.md
"""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np

from radarsense_dsp.windows import (
    CLASS_NAMES,
    STRIDE,
    WINDOW,
    far_span,
    index_digest,
    load_splits,
)
from replay import codec
from replay.index import ReplayIndex, usable_background_runs

ROOT = Path(__file__).resolve().parents[1]
FPS = 33
THRESHOLD = 0.8
COOLDOWN_NS = 600_000_000
NONE = 0
CHUNK = 256  # windows given to the model at once, to limit memory


class Detector:
    """The same rules as GestureDetector.kt: 2 confident predictions in a row, a cooldown, re-armed by "none"."""

    def __init__(self, threshold: float = THRESHOLD, cooldown_ns: int = COOLDOWN_NS):
        self.threshold = np.float32(threshold)
        self.cooldown_ns = cooldown_ns
        self.armed = True
        self.cooldown_end = None
        self.previous = None  # (class, confident)

    def on_prediction(self, cls: int, confidence: float, now_ns: int) -> int | None:
        if self.cooldown_end is not None and now_ns < self.cooldown_end:
            return None  # cooldown: ignore everything, also "none"
        confident = bool(np.float32(confidence) >= self.threshold)
        agrees = self.previous == (cls, True)
        self.previous = (cls, confident)
        if not self.armed:
            if cls == NONE:
                self.armed = True
            return None
        if cls != NONE and confident and agrees:
            self.armed = False
            self.cooldown_end = now_ns + self.cooldown_ns
            self.previous = None
            return cls
        return None


def window_starts(n_frames: int) -> range:
    """The first frame of every window that the app classifies in a clip of n_frames frames."""
    return range(0, n_frames - WINDOW + 1, STRIDE)


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def fires_in_run(probabilities: np.ndarray) -> list[int]:
    """Feed one run's windows, in order, to a new detector. Return the classes that fired."""
    detector = Detector()
    fired = []
    for k, p in enumerate(probabilities):
        cls = int(p.argmax())
        end_frame = WINDOW - 1 + k * STRIDE
        hit = detector.on_prediction(cls, p[cls], end_frame * 1_000_000_000 // FPS)
        if hit is not None:
            fired.append(hit)
    return fired


def per_minute(count: int, frames: int) -> float:
    return count / (frames / FPS / 60) if frames else 0.0


def summarize(runs: list[dict]) -> dict:
    """Add up the runs. Each run is {"frames": int, "windows": int, "fired": [class, ...]}."""
    windows = sum(r["windows"] for r in runs)
    fired = [c for r in runs for c in r["fired"]]
    return {
        "runs": len(runs),
        "windows": windows,
        "fires": len(fired),
        "by_class": [fired.count(c) for c in range(len(CLASS_NAMES))],
        # one window per STRIDE frames: the time the classifier is really deciding
        "per_min_classified": per_minute(len(fired), windows * STRIDE),
        # the first window of a run can never fire, so leave it out
        "per_min_can_fire": per_minute(len(fired), (windows - len(runs)) * STRIDE),
        # every background frame, also the ones that only refill the buffer (what a stopwatch on the app measures)
        "per_min_stream": per_minute(len(fired), sum(r["frames"] for r in runs)),
    }


def measure(index: ReplayIndex, classify) -> list[dict]:
    """Run every usable background run of the validation users. `classify` maps (N, 32, 3, 32, 32) to (N, 6) logits."""
    out, pending = [], []

    def flush():
        if not pending:
            return
        probabilities = softmax(classify(np.concatenate([w for _, w in pending])))
        at = 0
        for run, w in pending:
            run["fired"] = fires_in_run(probabilities[at : at + len(w)])
            at += len(w)
        pending.clear()

    for rec in index.recs[np.isin(index.recs["user"], index.val_users)]:
        s, length = int(rec["s"]), int(rec["length"])
        runs = usable_background_runs(s, length)
        if not runs:
            continue
        frames = index.reader.recording(int(rec["member"]), int(rec["recording"])).astype(np.float32)
        frames = codec.decode_frames(codec.encode_frames(frames))
        for r in runs:
            windows = np.stack([frames[r.start + w : r.start + w + WINDOW] for w in window_starts(len(r))])
            run = {
                "user": int(rec["user"]),
                "side": "before" if r.stop <= far_span(s, length)[0] else "after",
                "frames": len(r),
                "windows": len(windows),
            }
            out.append(run)
            pending.append((run, windows))
        if sum(len(w) for _, w in pending) >= CHUNK:
            flush()
    flush()
    return out


def report(runs: list[dict], header: list[str]) -> str:
    groups = [("All validation users", runs)]
    groups += [(f"user{u}", [r for r in runs if r["user"] == u]) for u in sorted({r["user"] for r in runs})]
    groups += [(f"Runs {side} the gesture", [r for r in runs if r["side"] == side]) for side in ("before", "after")]
    lines = [
        "# False triggers on background (offline)",
        "",
        *header,
        "",
        "| Group | Runs | Windows | Fires | Per min classified | Per min, windows that can fire | Per min of stream |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, group in groups:
        s = summarize(group)
        lines.append(
            f"| {name} | {s['runs']} | {s['windows']} | {s['fires']} | {s['per_min_classified']:.2f} "
            f"| {s['per_min_can_fire']:.2f} | {s['per_min_stream']:.2f} |"
        )
    by_class = summarize(runs)["by_class"]
    lines += ["", "Fires by class: " + ", ".join(f"{CLASS_NAMES[c]} {by_class[c]}" for c in range(1, len(CLASS_NAMES)))]
    lines += [
        "",
        ('"Background" means frames of gesture recordings at least 20 frames before or 10 frames after the labelled '
        "gesture. There are no recordings without a gesture. Every usable run is counted once. The replay server "
        "draws from these runs at random."),
        "",
    ]
    return "\n".join(lines)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True, help="a .tflite file")
    ap.add_argument("--version", required=True, help="the model version, e.g. cnn-v1-e12-fp16")
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    from export_check import (
        run_tflite,  # needs the export environment, so imported only when the script runs
    )

    index = ReplayIndex(args.cache, load_splits(ROOT / "training" / "splits.json"))
    runs = measure(index, lambda x: run_tflite(args.model, x))
    # The reports are left out: an older report on disk must not mark the code as changed.
    dirty = git("status", "--porcelain", "--", "training", "dsp", "backend/replay", ":(exclude)training/results")
    header = [
        f"Commit `{git('rev-parse', 'HEAD')}`" + (" with uncommitted changes" if dirty else "")
        + f" · cache `{index_digest(index.members)}`.",
        f"Model `{args.version}`, sha256 `{hashlib.sha256(args.model.read_bytes()).hexdigest()}`.",
        (f"Detector: threshold {THRESHOLD}, 2 in a row, cooldown {COOLDOWN_NS // 1_000_000} ms. "
        "Test users are not loaded."),
    ]
    text = report(runs, header)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
