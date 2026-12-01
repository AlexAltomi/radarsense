import json

import pytest
from fastapi.testclient import TestClient
from register_model import RegisterError, register

from app.main import create_app

MODEL = b"\x1c\x00\x00\x00TFL3" + b"\x02" * 40


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(models_dir=tmp_path / "models", db_path=tmp_path / "api.db", token="t"))


def export_dir(tmp_path):
    folder = tmp_path / "export"
    folder.mkdir()
    (folder / "model_fp32.tflite").write_bytes(MODEL)
    (folder / "model_card.json").write_text(json.dumps({"version": "v1"}), encoding="utf-8")
    return folder


def test_register_uploads_the_model_and_its_card(client, tmp_path):
    result = register(client, export_dir(tmp_path), "t")

    assert result["version"] == "v1"
    assert client.get("/api/models/v1/file").content == MODEL


def test_a_variant_gets_its_own_file_name_and_card(client, tmp_path):
    folder = export_dir(tmp_path)
    card = {"version": "v1", "validation": {"models": {"fp32": {}, "fp16": {}}}}
    (folder / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    (folder / "model_fp16.tflite").write_bytes(MODEL + b"16")

    result = register(client, folder, "t", variant="fp16")

    assert result["version"] == "v1-fp16"
    assert result["card"]["variant"] == "fp16"
    assert client.get("/api/models/v1-fp16/file").content == MODEL + b"16"
    assert json.loads((folder / "model_card.json").read_text(encoding="utf-8")) == card


def test_a_variant_without_results_in_the_card_is_not_registered(client, tmp_path):
    with pytest.raises(RegisterError, match="fp16"):
        register(client, export_dir(tmp_path), "t", variant="fp16")


def test_register_reports_why_the_server_refused(client, tmp_path):
    with pytest.raises(RegisterError, match="401"):
        register(client, export_dir(tmp_path), "wrong")


def test_register_reports_a_missing_file(client, tmp_path):
    with pytest.raises(RegisterError, match="model_fp32.tflite"):
        register(client, tmp_path, "t")
