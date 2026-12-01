"""Measure a running replay stream: frames received, frames per second and missing frames.

    python -m replay.check --url ws://127.0.0.1:8080/ws/stream --seconds 60

Exit code 0 means at least MIN_FPS frames per second and no gap in the sequence numbers.
"""
import argparse
import itertools
import json
import sys
import time

from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from replay.codec import unpack_frame

MIN_FPS = 32.0  # The server sends 33 frames per second.
RECEIVE_TIMEOUT_S = 10.0


def summarize(seqs: list[int], arrivals: list[float]) -> dict:
    """`seqs` are the sequence numbers in the order received, `arrivals` the arrival times in seconds."""
    span = arrivals[-1] - arrivals[0] if len(arrivals) > 1 else 0.0
    fps = (len(arrivals) - 1) / span if span > 0 else 0.0
    missing = sum(max(0, later - earlier - 1) for earlier, later in itertools.pairwise(seqs))
    return {"frames": len(seqs), "fps": fps, "missing": missing}


def _receive(url: str, user: str, gesture: str, seconds: float) -> tuple[list[int], list[float]]:
    seqs, arrivals = [], []
    with connect(url) as ws:
        ws.send(json.dumps({"type": "start", "user": user, "gesture": gesture, "loop": True}))
        while not arrivals or arrivals[-1] - arrivals[0] < seconds:
            message = ws.recv(timeout=RECEIVE_TIMEOUT_S)
            if isinstance(message, bytes):
                arrivals.append(time.monotonic())
                seqs.append(unpack_frame(message).seq)
                continue
            reply = json.loads(message)
            if reply.get("type") == "error":
                raise RuntimeError(reply.get("message"))
        ws.send(json.dumps({"type": "stop"}))
    return seqs, arrivals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="ws://127.0.0.1:8080/ws/stream")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--user", default="any")
    parser.add_argument("--gesture", default="any")
    args = parser.parse_args(argv)
    try:
        seqs, arrivals = _receive(args.url, args.user, args.gesture, args.seconds)
    except (OSError, WebSocketException, RuntimeError, TimeoutError) as e:
        print(f"Stream check failed: {e}", file=sys.stderr)
        return 1
    result = summarize(seqs, arrivals)
    ok = result["fps"] >= MIN_FPS and result["missing"] == 0
    print(f"frames {result['frames']}  fps {result['fps']:.2f}  missing {result['missing']}  {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
