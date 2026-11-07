"""Summarize several training runs (models and seeds) in training/results/seeds.md.

Usage: python training/seeds.py [--models cnn-v1 cnn-v1b] [--seeds 0 1 2] [--out FILE]

For each run the report gives the best-epoch validation macro-F1, the last-epoch validation macro-F1, the mean of the
last 5 epochs and the per-user accuracy of the best-epoch and the last-epoch checkpoint. Then it gives the mean and
the spread over the seeds. Only the validation users user3 and user5 are loaded. Every number carries the commit and
the cache id of the training run and the model name, and the report carries the commit it was produced at.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dsp"))
sys.path.insert(0, str(ROOT / "training"))

from baseline import evaluate, per_user_accuracy
from build_cache import build_commit
from eval import read_baseline
from model import GestureCNN
from train_data import predict

from radarsense_dsp.windows import (
    CacheReader,
    build_window_index,
    index_digest,
    load_complete_members,
    load_splits,
)

CACHE = ROOT / "data" / "processed"
SPLITS = ROOT / "training" / "splits.json"
RUNS = ROOT / "training" / "runs"
CHECKPOINTS = ROOT / "training" / "checkpoints"
OUT = ROOT / "training" / "results" / "seeds.md"
BASELINE = ROOT / "training" / "results" / "baseline.md"
LAST_N = 5
COLUMNS = ["best epoch", "best F1", "last-epoch F1", f"last-{LAST_N} mean F1", "user3 (best)", "user5 (best)", "user3 (last)", "user5 (last)"]


def read_log(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def user_accuracies(ckpt_path: Path, reader, rows, y, device) -> tuple[dict[int, float], float, int]:
    """Return the per-user accuracy, the macro-F1 and the epoch of one checkpoint on the validation windows."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = GestureCNN().to(device)
    model.load_state_dict(ckpt["model_state"])
    pred = predict(model, reader, rows, device).argmax(axis=1)
    users = {u: acc for u, (acc, _) in per_user_accuracy(rows["user"], y, pred).items()}
    return users, evaluate(y, pred)["macro_f1"], int(ckpt["epoch"])


def summarize_run(model: str, seed: int, args, reader, rows, y, device) -> dict:
    run = f"{model}-seed{seed}"
    log = read_log(args.runs_dir / run / "log.csv")
    f1 = np.array([float(r["val_macro_f1"]) for r in log])
    stamps = {(r["commit"], r["cache"], r["model"]) for r in log}
    if len(stamps) != 1 or next(iter(stamps))[2] != model:
        raise ValueError(f"The log of {run} has mixed or wrong stamps: {stamps}.")
    commit, cache, _ = next(iter(stamps))
    best_epoch = int(np.argmax(f1)) + 1
    out = {
        "model": model, "seed": seed, "epochs": len(f1), "commit": commit, "cache": cache,
        "best epoch": best_epoch, "best F1": f1.max(), "last-epoch F1": f1[-1], f"last-{LAST_N} mean F1": f1[-LAST_N:].mean(),
    }
    for tag, name in (("best", "best.pt"), ("last", "last.pt")):
        users, macro, epoch = user_accuracies(args.checkpoints_dir / run / name, reader, rows, y, device)
        expected = best_epoch if tag == "best" else len(f1)
        if epoch != expected or abs(macro - f1[expected - 1]) > 2e-3:
            raise ValueError(
                f"The {name} checkpoint of {run} (epoch {epoch}, macro-F1 {macro:.4f}) does not match its log "
                f"(epoch {expected}, macro-F1 {f1[expected - 1]:.4f})."
            )
        out[f"user3 ({tag})"], out[f"user5 ({tag})"] = users[3], users[5]
    return out


def fmt(col: str, v: float) -> str:
    return f"{int(v)}" if col == "best epoch" else f"{v:.4f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--splits", type=Path, default=SPLITS)
    ap.add_argument("--runs-dir", type=Path, default=RUNS)
    ap.add_argument("--checkpoints-dir", type=Path, default=CHECKPOINTS)
    ap.add_argument("--baseline", type=Path, default=BASELINE)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--models", nargs="+", default=["cnn-v1", "cnn-v1b"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    members = load_complete_members(args.cache, load_splits(args.splits))
    cache_id, commit = index_digest(members), build_commit()
    val_rows = build_window_index(args.cache, members).split_rows("val")
    y = val_rows["cls"].astype(int)
    reader = CacheReader(args.cache, members)

    runs = {m: [summarize_run(m, s, args, reader, val_rows, y, device) for s in args.seeds] for m in args.models}
    baselines = read_baseline(args.baseline)

    report_stamp = f"commit `{commit}` · cache `{cache_id}`"
    out = ["# Seeds: cnn-v1 and cnn-v1b over several seeds", "", f"This report was produced at {report_stamp}.", ""]
    out += [
        (
            "All numbers are on the validation users user3 and user5 only; test users are never loaded. The F1 columns "
            "are the macro-F1 over the validation windows. The best epoch is chosen on the same validation users, so "
            f"the best-epoch numbers are optimistic. The last-epoch and last-{LAST_N}-epoch numbers do not depend on "
            "that choice. A run ends early when the macro-F1 has not improved for 5 epochs, so \"last\" means the last "
            "epoch that was run. The per-user columns are accuracies of the best-epoch checkpoint (best) and of the "
            "last-epoch checkpoint (last)."
        ),
        "",
        (
            "cnn-v1 is the original recipe: a cosine schedule over 30 epochs and at most 30 epochs. cnn-v1b is the same "
            "model and settings with a cosine schedule over 15 epochs and at most 15 epochs. Each row is stamped with "
            "the commit and cache id of its training run and the model name."
        ),
        "",
    ]
    ref = ", ".join(f"{n} {b['macro_f1']:.4f} (single run, {b['stamp']} · model `{n}`)" for n, b in baselines.items())
    out += [f"For reference, the baseline macro-F1 values are {ref}.", ""]

    for model, rs in runs.items():
        out += [f"## {model}", ""]
        out += ["| seed | epochs run | " + " | ".join(COLUMNS) + " | stamp |", "|" + "---|" * (len(COLUMNS) + 3)]
        for r in rs:
            stamp = f"commit `{r['commit']}` · cache `{r['cache']}` · model `{model}`"
            out.append(f"| {r['seed']} | {r['epochs']} | " + " | ".join(fmt(c, r[c]) for c in COLUMNS) + f" | {stamp} |")
        stamps = sorted({f"commit `{r['commit']}` · cache `{r['cache']}` · model `{model}`" for r in rs})
        agg_stamp = " ; ".join(stamps)
        n = len(rs)
        for label, f in (
            (f"mean over {n} seeds", lambda v: v.mean()),
            (f"standard deviation over {n} seeds", lambda v: v.std(ddof=1) if len(v) > 1 else float("nan")),
            ("minimum", lambda v: v.min()),
            ("maximum", lambda v: v.max()),
        ):
            cells = []
            for c in COLUMNS:
                v = f(np.array([float(r[c]) for r in rs]))
                cells.append(f"{v:.1f}" if c == "best epoch" else f"{v:.4f}")
            out.append(f"| {label} | | " + " | ".join(cells) + f" | {agg_stamp} |")
        out.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out), encoding="utf-8")
    for model, rs in runs.items():
        v = np.array([r[f"last-{LAST_N} mean F1"] for r in rs])
        b = np.array([r["best F1"] for r in rs])
        print(f"{model}: best F1 {b.mean():.4f} +- {b.std(ddof=1):.4f}, last-{LAST_N} mean F1 {v.mean():.4f} +- {v.std(ddof=1):.4f}.")
    print(f"Wrote {args.out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
