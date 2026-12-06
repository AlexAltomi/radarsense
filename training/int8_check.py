"""Decide whether a .tflite file is really quantized to INT8, or only looks like it.

The Week 4 export wrapped float32 weights in quantize and dequantize steps. That file was larger than the FP32 file
(283,424 bytes against 269,544 bytes), but its macro-F1 still passed the 1-point check, so the check did not catch it.
This module adds the missing test: a real INT8 model stores its weights in 8 bits, so it is clearly smaller than the
FP32 model.

The decision is made by `judge`, which needs only sizes and a tensor list, so it is tested without LiteRT. `tensors_of`
reads the tensor list with ai-edge-litert and works on Windows (.venv-export) and in Colab.

Usage: python training/int8_check.py --fp32 model_fp32.tflite --candidate model_int8.tflite
Exit code 0 means "real INT8", 1 means "not real INT8", 2 means that a file could not be read.
"""
import argparse
import sys
from pathlib import Path

MAX_SIZE_RATIO = 0.6  # A model with 8-bit weights should be well under 60% of the float32 file.
INT_DTYPES = ("int8", "uint8")


def tensors_of(path: Path) -> list[dict]:
    """Return name, shape and dtype name of every tensor of a .tflite file."""
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    return [
        {"name": d["name"], "shape": [int(s) for s in d["shape"]], "dtype": getattr(d["dtype"], "__name__", str(d["dtype"]))}
        for d in interpreter.get_tensor_details()
    ]


def judge(fp32_size: int, candidate_size: int, tensors: list[dict]) -> tuple[bool, str]:
    """Return (is_real_int8, reason in plain English)."""
    ratio = candidate_size / fp32_size
    n_int = sum(1 for t in tensors if t["dtype"] in INT_DTYPES)
    if n_int == 0:
        return False, f"No 8-bit tensor was found, so the weights are not quantized (size is {ratio:.0%} of FP32)."
    if ratio > MAX_SIZE_RATIO:
        return False, (
            f"The file is {ratio:.0%} of the FP32 size (limit {MAX_SIZE_RATIO:.0%}), although it has {n_int} 8-bit "
            "tensors. The weights are probably still stored as float32 and only wrapped in quantize steps."
        )
    return True, f"The file is {ratio:.0%} of the FP32 size and has {n_int} 8-bit tensors, so the weights are stored in 8 bits."


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        fp32_size, size = args.fp32.stat().st_size, args.candidate.stat().st_size
        ok, reason = judge(fp32_size, size, tensors_of(args.candidate))
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: could not check {args.candidate}: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    print(f"{args.candidate.name}: {size:,} bytes against {fp32_size:,} bytes for {args.fp32.name}.")
    print(("REAL INT8. " if ok else "NOT REAL INT8. ") + reason)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
