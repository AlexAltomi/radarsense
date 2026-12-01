import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

TOKEN = "test-token"
MODEL = b"\x1c\x00\x00\x00TFL3" + b"\x01" * 100


@pytest.fixture
def client(tmp_path):
    app = create_app(models_dir=tmp_path / "models", db_path=tmp_path / "db" / "api.db", token=TOKEN)
    return TestClient(app)


def card(version="cnn-v1-e12", **extra):
    return {"version": version, "test": {"macro_f1": None}, **extra}


def upload(client, version="cnn-v1-e12", model=MODEL, token=TOKEN, card_text=None):
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    text = json.dumps(card(version)) if card_text is None else card_text
    files = {"model": ("model.tflite", model), "card": ("model_card.json", text.encode())}
    return client.post("/api/models", headers=headers, files=files)


def test_empty_registry_has_no_latest(client):
    assert client.get("/api/models/latest").status_code == 404


def test_registered_model_is_latest_and_downloads_with_the_same_hash(client):
    assert upload(client).status_code == 201

    latest = client.get("/api/models/latest").json()
    assert latest["version"] == "cnn-v1-e12"
    assert latest["sha256"] == hashlib.sha256(MODEL).hexdigest()
    assert latest["size_bytes"] == len(MODEL)
    assert latest["test_macro_f1"] is None
    assert latest["card"] == card()
    assert latest["created_at"]

    download = client.get("/api/models/cnn-v1-e12/file")
    assert download.status_code == 200
    assert hashlib.sha256(download.content).hexdigest() == latest["sha256"]


def test_latest_is_the_last_one_registered(client):
    upload(client, "b-second-name")
    upload(client, "a-first-name", model=MODEL + b"x")

    assert client.get("/api/models/latest").json()["version"] == "a-first-name"
    assert client.get("/api/models/b-second-name/file").content == MODEL


@pytest.mark.parametrize("token", [None, "wrong", ""])
def test_upload_needs_the_token(client, token):
    assert upload(client, token=token).status_code == 401
    assert client.get("/api/models/latest").status_code == 404


def test_uploads_are_refused_when_no_token_is_set(tmp_path):
    app = create_app(models_dir=tmp_path / "models", db_path=tmp_path / "api.db", token="")

    assert upload(TestClient(app), token="").status_code == 503
    assert not (tmp_path / "models").exists()


@pytest.mark.parametrize("version", ["cnn-v1-e12", "CNN-V1-E12"])
def test_a_version_cannot_be_registered_twice(client, version):
    upload(client)

    assert upload(client, version, model=MODEL + b"x").status_code == 409
    assert client.get("/api/models/cnn-v1-e12/file").content == MODEL


@pytest.mark.parametrize("version", ["../../x", "a/b", "a\\b", "", ".hidden", "x" * 65, 7, None, "latest\n"])
def test_a_bad_version_name_is_refused(client, version):
    assert upload(client, card_text=json.dumps({"version": version})).status_code == 422


def test_version_text_is_not_run_as_sql(client):
    assert upload(client, card_text=json.dumps({"version": "x'; DROP TABLE models;--"})).status_code == 422
    upload(client)

    assert client.get("/api/models/x' OR '1'='1/file").status_code == 404
    assert client.get("/api/models/latest").status_code == 200


@pytest.mark.parametrize("card_text", ["not json", "[1]", "{}"])
def test_a_bad_card_is_refused(client, card_text):
    assert upload(client, card_text=card_text).status_code == 422


def test_a_file_that_is_not_a_tflite_model_is_refused(client):
    assert upload(client, model=b"hello world, not a model").status_code == 422


def test_a_model_over_the_size_limit_is_refused(tmp_path):
    app = create_app(models_dir=tmp_path / "m", db_path=tmp_path / "api.db", token=TOKEN, max_model_bytes=50)

    assert upload(TestClient(app)).status_code == 413


def test_a_huge_request_is_refused_before_it_is_read(tmp_path):
    app = create_app(models_dir=tmp_path / "m", db_path=tmp_path / "api.db", token=TOKEN, max_model_bytes=50)

    assert upload(TestClient(app), model=MODEL + b"x" * 2_000_000).status_code == 413


def test_an_upload_without_a_declared_length_is_refused(client):
    r = client.post("/api/models", headers={"Authorization": f"Bearer {TOKEN}"}, content=iter([b"x"]))

    assert r.status_code == 411


def test_an_unknown_version_has_no_file(client):
    assert client.get("/api/models/nothing/file").status_code == 404


def test_empty_registry_lists_nothing(client):
    assert client.get("/api/models").json() == []


def test_the_list_has_the_newest_first_and_the_fields_of_latest(client):
    upload(client, "cnn-v1-e12")
    upload(client, "cnn-v1-e13", model=MODEL + b"x")

    listed = client.get("/api/models").json()

    assert [m["version"] for m in listed] == ["cnn-v1-e13", "cnn-v1-e12"]
    assert listed[0] == client.get("/api/models/latest").json()
