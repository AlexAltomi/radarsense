"""POST /api/metrics: no token, only small and strictly checked batches, a bounded table."""
import json
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

TOKEN = "test-token"
GOOD = {
    "device": "Google sdk_gphone64",
    "model_version": "cnn-v1-e12-fp16",
    "latency_p50_ms": 40.5,
    "latency_p95_ms": 71.0,
    "n_predictions": 495,
    "n_gestures": 6,
}


def make_client(tmp_path, token=TOKEN, **extra):
    app = create_app(models_dir=tmp_path / "models", db_path=tmp_path / "db" / "api.db", token=token, **extra)
    return TestClient(app)


@pytest.fixture
def client(tmp_path):
    return make_client(tmp_path)


def rows(tmp_path):
    with closing(sqlite3.connect(tmp_path / "db" / "api.db")) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute("SELECT * FROM metrics ORDER BY id")]


def post_raw(client, body, content_type="application/json"):
    return client.post("/api/metrics", content=body, headers={"Content-Type": content_type})


def test_a_batch_is_stored_without_a_token(client, tmp_path):
    response = client.post("/api/metrics", json=GOOD)

    assert response.status_code == 201
    assert response.json() == {"status": "stored"}
    [row] = rows(tmp_path)
    assert {key: row[key] for key in GOOD} == GOOD
    assert row["received_at"]


def test_whole_number_latencies_are_accepted(client):
    # Android's JSON writer drops the ".0" of a whole number.
    assert client.post("/api/metrics", json=GOOD | {"latency_p50_ms": 40, "latency_p95_ms": 71}).status_code == 201


def test_stored_even_when_no_upload_token_is_set(tmp_path):
    assert make_client(tmp_path, token="").post("/api/metrics", json=GOOD).status_code == 201


def test_model_upload_still_needs_the_token(client):
    assert client.post("/api/models").status_code == 401
    assert client.post("/api/metrics/", json=GOOD).status_code == 401
    assert client.post("/api/metricsx", json=GOOD).status_code == 401


def test_a_forged_host_header_does_not_skip_the_token(client):
    forged = {"Host": "x/api/metrics?", "Content-Type": "application/json"}

    assert client.post("/api/models", headers=forged, content=b"{}").status_code == 401


@pytest.mark.parametrize(
    "change",
    [
        {"extra": 1},
        {"n_predictions": 0},
        {"n_predictions": 100001},
        {"n_predictions": True},
        {"n_predictions": "5"},
        {"n_gestures": -1},
        {"n_gestures": 496},
        {"latency_p50_ms": 72.0},
        {"latency_p50_ms": -1},
        {"latency_p95_ms": 60001},
        {"device": ""},
        {"device": "x" * 65},
        {"device": "é"},
        {"device": "line\nbreak"},
        {"model_version": "../x"},
        {"model_version": "v" * 65},
    ],
)
def test_bad_values_are_refused(client, tmp_path, change):
    assert client.post("/api/metrics", json=GOOD | change).status_code == 422
    assert not (tmp_path / "db" / "api.db").exists()


def test_a_missing_field_is_refused(client):
    body = {key: value for key, value in GOOD.items() if key != "n_gestures"}

    assert client.post("/api/metrics", json=body).status_code == 422


@pytest.mark.parametrize("body", [b"[]", b"not json", b"", b"\xff\xfe", b"[" * 2000])
def test_a_body_that_is_not_an_object_is_refused(client, body):
    assert post_raw(client, body).status_code in (411, 422)


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_a_number_that_is_not_finite_is_refused(client, number):
    body = json.dumps(GOOD).replace("40.5", number)

    assert post_raw(client, body.encode()).status_code == 422


def test_content_type_must_be_json(client):
    assert post_raw(client, json.dumps(GOOD).encode(), "text/plain").status_code == 415
    assert post_raw(client, json.dumps(GOOD).encode(), "application/json; charset=utf-8").status_code == 201


def test_a_large_body_is_refused(client):
    assert post_raw(client, json.dumps(GOOD).encode() + b" " * 3000).status_code == 413


def test_the_limit_is_exactly_2048_bytes(client):
    body = json.dumps(GOOD).encode()

    assert post_raw(client, body.ljust(2048)).status_code == 201
    assert post_raw(client, body.ljust(2049)).status_code == 413


def test_a_body_longer_than_it_declares_is_refused(client, tmp_path):
    headers = {"Content-Type": "application/json", "Content-Length": "100"}
    body = json.dumps(GOOD).encode().ljust(5000)

    assert client.post("/api/metrics", content=body, headers=headers).status_code == 413
    assert not (tmp_path / "db" / "api.db").exists()


def test_length_must_be_declared(client):
    assert post_raw(client, iter([json.dumps(GOOD).encode()])).status_code == 411


def test_only_the_newest_rows_are_kept(tmp_path):
    client = make_client(tmp_path, max_metric_rows=3)
    for n in range(1, 6):
        assert client.post("/api/metrics", json=GOOD | {"n_predictions": 100 + n}).status_code == 201

    assert [row["n_predictions"] for row in rows(tmp_path)] == [103, 104, 105]


def test_the_summary_of_an_empty_database_is_empty(client):
    assert client.get("/api/metrics/summary").json() == {"batches": [], "totals": []}


def test_the_summary_has_batches_oldest_first_without_the_device_and_totals_per_version(client):
    client.post("/api/metrics", json=GOOD | {"n_predictions": 100, "n_gestures": 2, "latency_p50_ms": 30})
    client.post("/api/metrics", json=GOOD | {"n_predictions": 50, "n_gestures": 1})
    client.post("/api/metrics", json=GOOD | {"model_version": "other", "n_predictions": 7, "n_gestures": 0})

    summary = client.get("/api/metrics/summary").json()

    assert [b["n_predictions"] for b in summary["batches"]] == [100, 50, 7]
    assert set(summary["batches"][0]) == {
        "received_at", "model_version", "latency_p50_ms", "latency_p95_ms", "n_predictions", "n_gestures",
    }
    assert summary["batches"][0]["latency_p50_ms"] == 30
    assert summary["totals"] == [
        {"model_version": "cnn-v1-e12-fp16", "batches": 2, "windows": 150, "fires": 3},
        {"model_version": "other", "batches": 1, "windows": 7, "fires": 0},
    ]


def test_the_summary_returns_only_the_newest_batches_but_totals_count_all(tmp_path):
    client = make_client(tmp_path, summary_limit=2)
    for n in range(1, 5):
        client.post("/api/metrics", json=GOOD | {"n_predictions": 100 + n})

    summary = client.get("/api/metrics/summary").json()

    assert [b["n_predictions"] for b in summary["batches"]] == [103, 104]
    assert summary["totals"][0]["batches"] == 4
