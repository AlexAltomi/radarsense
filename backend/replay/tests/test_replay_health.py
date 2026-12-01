"""The health check that Docker Compose polls."""
from fastapi.testclient import TestClient

from replay.server import create_app


def test_health_ok(cache_dir, splits_path):
    with TestClient(create_app(cache_dir, splits_path)) as client:  # The context runs the lifespan, which builds the index.
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "replay"}
