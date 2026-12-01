"""The health check that Docker Compose polls."""
import pytest
from fastapi.testclient import TestClient

from replay.server import create_app


def test_health_ok(cache_dir, splits_path):
    with TestClient(create_app(cache_dir, splits_path)) as client:  # The context runs the lifespan, which builds the index.
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "replay"}


def test_empty_cache_stops_startup(tmp_path, splits_path):
    """A missing or empty data folder must not give a healthy server that cannot stream anything."""
    with pytest.raises(RuntimeError, match="No usable recordings in"), TestClient(create_app(tmp_path, splits_path)):
        pass
