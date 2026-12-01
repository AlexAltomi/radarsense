"""Upload an exported model and its model card to the API.

Usage, from the repository root, with the API running and RADARSENSE_UPLOAD_TOKEN set:

    .venv\\Scripts\\python.exe training/register_model.py --dir data/models/cnn-v1-e12

With --variant fp16 it uploads model_fp16.tflite of the same checkpoint as version <version>-fp16. The card it sends
says which file it describes. The card on disk is not changed.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import httpx

CARD_NAME = "model_card.json"
DEFAULT_MODEL = "model_fp32.tflite"
VARIANTS = ("fp16",)
DEFAULT_URL = "http://127.0.0.1:8080"
TOKEN_VARIABLE = "RADARSENSE_UPLOAD_TOKEN"


class RegisterError(Exception):
    """The model could not be registered. The message says why."""


def variant_card(raw: bytes, variant: str) -> bytes:
    """The card for another exported file of the same checkpoint: its own version name and the variant it is."""
    card = json.loads(raw)
    if variant not in card.get("validation", {}).get("models", {}):
        raise RegisterError(f"the model card has no validation results for {variant}")
    card["version"] = f"{card['version']}-{variant}"
    card["variant"] = variant
    return json.dumps(card).encode()


def register(
    client: httpx.Client, folder: Path, token: str, model_name: str = DEFAULT_MODEL, variant: str | None = None
) -> dict:
    """Upload `folder/model_name` with `folder/model_card.json` and return the server's description of it.

    With a variant, the file is `model_<variant>.tflite` and the card is adjusted to it.
    """
    if variant is not None:
        model_name = f"model_{variant}.tflite"
    model, card = Path(folder) / model_name, Path(folder) / CARD_NAME
    for path in (model, card):
        if not path.is_file():
            raise RegisterError(f"missing file: {path}")
    card_bytes = card.read_bytes()
    if variant is not None:
        card_bytes = variant_card(card_bytes, variant)
    response = client.post(
        "/api/models",
        headers={"Authorization": f"Bearer {token}"},
        files={"model": (model.name, model.read_bytes()), "card": (card.name, card_bytes)},
    )
    if response.status_code != 201:
        raise RegisterError(f"the server answered {response.status_code}: {response.text}")
    return response.json()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, required=True, help="folder with the model and model_card.json")
    ap.add_argument("--file", default=DEFAULT_MODEL, help="model file name inside --dir")
    ap.add_argument("--variant", choices=VARIANTS, help="register another exported file of the same checkpoint")
    ap.add_argument("--url", default=DEFAULT_URL, help="address of the API")
    args = ap.parse_args(argv)
    token = os.environ.get(TOKEN_VARIABLE, "")
    if not token:
        print(f"Set {TOKEN_VARIABLE} first.", file=sys.stderr)
        return 1
    try:
        with httpx.Client(base_url=args.url, timeout=60) as client:
            result = register(client, args.dir, token, args.file, args.variant)
    except (RegisterError, httpx.HTTPError) as e:
        print(f"Not registered: {e}", file=sys.stderr)
        return 1
    print(f"Registered {result['version']} ({result['size_bytes']} bytes, sha256 {result['sha256']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
