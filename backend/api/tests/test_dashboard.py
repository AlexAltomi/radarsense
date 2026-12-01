"""The dashboard page and its files: what is served, with which headers, and that no text is turned into HTML."""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

STATIC = Path(__file__).parents[1] / "app" / "static"


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(models_dir=tmp_path / "models", db_path=tmp_path / "db" / "api.db", token="t"))


def test_the_page_is_html_with_a_strict_content_security_policy(client):
    response = client.get("/dashboard")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    policy = response.headers["content-security-policy"]
    assert "default-src 'self'" in policy and "unsafe-inline" not in policy and "unsafe-eval" not in policy
    assert response.headers["x-content-type-options"] == "nosniff"


def test_the_page_has_no_inline_script_style_or_handler(client):
    html = client.get("/dashboard").text

    assert not re.search(r"<script(?![^>]*\bsrc=)", html)
    assert "<style" not in html and "style=" not in html
    assert not re.search(r"\son[a-z]+\s*=", html)


@pytest.mark.parametrize(
    ("name", "kind"),
    [("chart.umd.js", "javascript"), ("dashboard.js", "javascript"), ("dashboard.css", "text/css")],
)
def test_the_files_of_the_page_are_served(client, name, kind):
    response = client.get(f"/dashboard/{name}")

    assert response.status_code == 200
    assert kind in response.headers["content-type"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert len(response.content) > 100


def test_chart_js_is_the_pinned_version(client):
    assert b"Chart.js v4.6.2" in client.get("/dashboard/chart.umd.js").content[:200]


@pytest.mark.parametrize("path", ["/dashboard/main.py", "/dashboard/..%2Fmain.py", "/dashboard/../main.py", "/dashboard/chart.LICENSE.md"])
def test_nothing_else_is_reachable(client, path):
    assert client.get(path).status_code == 404


def test_the_script_never_writes_text_as_html():
    script = (STATIC / "dashboard.js").read_text(encoding="utf-8")

    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(|new Function", script)
