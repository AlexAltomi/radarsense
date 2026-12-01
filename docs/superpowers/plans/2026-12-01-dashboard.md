# Dashboard Implementation Plan

> Run natively, task by task, with the tests first.

**Goal:** `/dashboard` shows registered models, the confusion matrix of the chosen one and the metrics latency over time.

**Spec:** `docs/superpowers/specs/2026-12-01-dashboard-design.md`

## Global constraints

- No token for the new GET routes; they only read. Nothing received from a client is written as HTML.
- Test users are never involved; the matrix comes from the card.
- Python only through `.venv\Scripts\python.exe`; plain-English comments; no commits by Claude.

## Review Focus

- A model card or version string with HTML in it must not run as script (the page uses `textContent` only; the CSP forbids inline script).
- An empty database (no models, no metrics table yet) gives empty lists, not a 500.
- A card with a broken or missing `confusion` field shows a message, not an error.

### Task 1: `GET /api/models`
Files: `backend/api/app/registry.py` (`Registry.all() -> list[Row]`, newest first), `app/main.py`, `tests/test_models.py`.
Tests: empty registry -> `[]`; two uploads -> newest first with the keys of "latest".

### Task 2: `GET /api/metrics/summary`
Files: `app/metrics.py` (`MetricsStore.summary(limit=200) -> dict`), `app/main.py`, `tests/test_metrics.py`.
Tests: empty (no table yet) -> empty lists; rows come back oldest first, without `device`; totals per model version add up; limit respected.

### Task 3: static routes and headers
Files: `app/main.py`, `app/static/` (chart.umd.js, dashboard.html, dashboard.js), `tests/test_dashboard.py`.
Tests: `/dashboard` is HTML with the CSP header and no inline script; `/dashboard/chart.umd.js` and `/dashboard/dashboard.js` are served as JavaScript; no other file under the folder is reachable (`/dashboard/../main.py`).

### Task 4: the page
`dashboard.html` and `dashboard.js`: three sections as in the spec, drawn with `textContent` and Chart.js. Checked in a browser against the Docker stack.

### Task 5: Caddy, README, checks
`backend/caddy/Caddyfile` routes `/dashboard*` to the API. README section. Full pytest and ruff. `docker compose up -d --build`, browser check with real data, then one independent review of the branch.
