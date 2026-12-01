"""Upload an exported model and its model card to the API.

Usage, from the repository root, with the API running and RADARSENSE_UPLOAD_TOKEN set:

    .venv\\Scripts\\python.exe training/register_model.py --dir data/models/cnn-v1-e12
"""
import argparse
import os
import sys
from pathlib import Path

import httpx

CARD_NAME = "model_card.json"
DEFAULT_MODEL = "model_fp32.tflite"
DEFAULT_URL = "http://127.0.0.1:8080"
TOKEN_VARIABLE = "RADARSENSE_UPLOAD_TOKEN"


class RegisterError(Exception):
    """The model could not be registered. The message says why."""


def register(client: httpx.Client, folder: Path, token: str, model_name: str = DEFAULT_MODEL) -> dict:
    """Upload `folder/model_name` with `folder/model_card.json` and return the server's description of it."""
    model, card = Path(folder) / model_name, Path(folder) / CARD_NAME
    for path in (model, card):
        if not path.is_file():
            raise RegisterError(f"missing file: {path}")
    response = client.post(
        "/api/models",
        headers={"Authorization": f"Bearer {token}"},
        files={"model": (model.name, model.read_bytes()), "card": (card.name, card.read_bytes())},
    )
    if response.status_code != 201:
        raise RegisterError(f"the server answered {response.status_code}: {response.text}")
    return response.json()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, required=True, help="folder with the model and model_card.json")
    ap.add_argument("--file", default=DEFAULT_MODEL, help="model file name inside --dir")
    ap.add_argument("--url", default=DEFAULT_URL, help="address of the API")
    args = ap.parse_args(argv)
    token = os.environ.get(TOKEN_VARIABLE, "")
    if not token:
        print(f"Set {TOKEN_VARIABLE} first.", file=sys.stderr)
        return 1
    try:
        with httpx.Client(base_url=args.url, timeout=60) as client:
            result = register(client, args.dir, token, args.file)
    except (RegisterError, httpx.HTTPError) as e:
        print(f"Not registered: {e}", file=sys.stderr)
        return 1
    print(f"Registered {result['version']} ({result['size_bytes']} bytes, sha256 {result['sha256']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
