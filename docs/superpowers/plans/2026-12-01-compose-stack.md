# Docker Compose stack Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:executing-plans (or subagent-driven-development) task by task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** `docker compose up` runs Caddy, the replay server and the API, reachable on port 8080.

**Architecture:** Caddy is the only published port and forwards `/ws/*` to replay and `/api/*` to the API. Both Python images are built from the repository root; data is mounted at run time.

**Tech Stack:** Docker Compose v5, `caddy:2`, `python:3.12-slim`, FastAPI, Uvicorn; Kotlin for the app default.

**Spec:** `docs/superpowers/specs/2026-12-01-compose-stack-design.md`

## Global Constraints

- Published port: `127.0.0.1:8080` only. Replay 8001 and API 8002 are internal.
- `RADARSENSE_DATA_DIR` (default `./data`) holds `processed` (read-only), `models`, `db`.
- Only the API container gets `RADARSENSE_UPLOAD_TOKEN`. `.env` is never read by us, copied into an image or printed: do not run `docker compose config` or `docker inspect` on the API.
- `RADARSENSE_ALLOW_TEST` is set nowhere. `training/splits.json` is not edited.
- Containers run as a normal user. Package versions equal those in `requirements.txt`.
- Python runs with `.venv\Scripts\python.exe`. The user commits and pushes; no co-author lines.
- Branch: `feat/compose-stack`.

## Review Focus

- Data folder missing or empty: replay stops with a readable message, the API and Caddy stay up (Task 4).
- No `.env` or no token: the stack starts and an upload gets 503 (Task 4).
- Port 8080 already taken by a natively started API: say so in the README; stop such servers before Task 4.
- `.env`, `data`, `.venv` reaching an image: checked by listing the image contents (Task 3, 4).
- The app still holds the old 8001 address in DataStore: README says to tap Reset to defaults (Task 5).

---

### Task 1: Replay health endpoint

**Files:** Modify `backend/replay/replay/server.py`; create `backend/replay/tests/test_replay_health.py`.

**Interfaces:** Produces `GET /health` -> `{"status": "ok", "service": "replay"}`, served only after the lifespan has built the index.

- [ ] Write `test_health_ok(cache_dir, splits_path)`: inside `with TestClient(create_app(cache_dir, splits_path)) as client`, assert status 200 and the JSON above.
- [ ] Run `.venv\Scripts\python.exe -m pytest backend\replay\tests\test_replay_health.py -q`: fails with 404.
- [ ] Add the route in `create_app`. Run again: passes.

### Task 2: Stream check tool

**Files:** Create `backend/replay/replay/check.py`, `backend/replay/tests/test_replay_check.py`.

**Interfaces:** Produces `summarize(seqs: list[int], arrivals: list[float]) -> dict` with keys `frames`, `fps` ((n-1) / (last - first)), `missing` (gaps in seq), and `main(argv) -> int`; CLI `python -m replay.check --url ws://127.0.0.1:8080/ws/stream --seconds 60`, exit 1 if `fps < 32` or `missing > 0`.

- [ ] Tests: `test_even_stream` (34 frames, seqs 0..33, arrivals i/33: frames 34, fps 33.0, missing 0); `test_gap_is_counted` (seqs [0, 1, 4]: missing 2); `test_too_few_frames` (one frame: fps 0.0).
- [ ] Run them: fail on import. Implement with `websockets.sync.client`, start message `{"type":"start","user":"any","gesture":"any","loop":true}`, `codec.unpack_frame` or the header struct for the sequence number. Run: pass.
- [ ] Baseline against the native server on 8001 for 60 s and note the fps.

### Task 3: Replay image and the data speed test (decision point)

**Files:** Create `.dockerignore`, `backend/replay/Dockerfile`, `backend/replay/requirements.txt` (numpy, fastapi, starlette, uvicorn, websockets and their pinned dependencies).

**Interfaces:** Image `radarsense-replay`, build context the repository root, code under `/app` keeping `backend/replay`, `dsp`, `training/splits.json`; env `RADARSENSE_CACHE_DIR=/data/processed`, `RADARSENSE_SPLITS=/app/training/splits.json`, `PYTHONPATH=/app/dsp:/app/backend/replay`; port 8001; non-root.

- [ ] `.dockerignore`: ignore everything, then allow `backend/`, `dsp/radarsense_dsp/`, `training/splits.json`; exclude `**/tests`, `**/__pycache__`.
- [ ] Build; list `/app` in a throwaway container: no `.env`, data or venv.
- [ ] `docker run --rm -p 127.0.0.1:8011:8001 -v D:\radarsense\data\processed:/data/processed:ro` (through the junction). Note whether it mounts; if not, use `D:\radarsense-data\processed`.
- [ ] Run the check for 60 s on 8011, with the `any` and `background` sources. Pass: fps >= 32, missing 0. **If it fails, stop and ask the user.**
- [ ] User commits Tasks 1 to 3: `git commit -m "Replay: health endpoint, stream check and Docker image"`.

### Task 4: API image, Compose and Caddy

**Files:** Create `backend/api/Dockerfile`, `backend/api/requirements.txt` (fastapi, starlette, uvicorn, python-multipart and pinned dependencies), `docker-compose.yml`, `backend/caddy/Caddyfile`; modify `.dockerignore` if needed.

**Interfaces:** API image: `app` on port 8002, env `RADARSENSE_MODELS_DIR=/data/models/registry`, `RADARSENSE_DB_PATH=/data/db/api.db`, non-root. Compose services `caddy`, `replay`, `api`; mounts `${RADARSENSE_DATA_DIR:-./data}/processed|models|db`; `environment: RADARSENSE_UPLOAD_TOKEN: ${RADARSENSE_UPLOAD_TOKEN:-}`; health checks with `urllib.request` on `/health` and `/api/health`; replay `start_period` long enough for the index. Caddyfile: site `:8080`, `handle /ws/*` -> `replay:8001`, `handle /api/*` -> `api:8002`.

- [ ] Stop the native servers on 8080 and 8001.
- [ ] Write the files; `docker compose up -d --build`; `docker compose ps` shows both health checks healthy.
- [ ] `GET http://127.0.0.1:8080/api/health` -> `{"status":"ok","service":"api"}`; `GET /api/models/latest` returns the registered version and the downloaded file has its SHA-256.
- [ ] Stream check through 8080 for 60 s: passes.
- [ ] `netstat` shows 8080 on 127.0.0.1 only.
- [ ] With `RADARSENSE_DATA_DIR` pointing at an empty temp folder: replay logs a readable error, `/api/health` still answers. With no token: `POST /api/models` -> 503.

### Task 5: App default address and README

**Files:** Modify `android/.../data/net/StreamProtocol.kt`, `android/app/src/test/java/com/radarsense/app/domain/SettingsValidationTest.kt`, `README.md`.

- [ ] Change the expected default in the test to `ws://10.0.2.2:8080/ws/stream`; run `testDebugUnitTest`: that test fails.
- [ ] Change `DEFAULT_URL` and its comment; run again: all tests pass; `assembleDebug` succeeds.
- [ ] README: start with `docker compose up --build`, set `RADARSENSE_DATA_DIR`, token in `.env`, run without Docker, port conflict, Reset to defaults in the app.

### Task 6: Fresh clone and emulator

- [ ] After the user commits Tasks 4 and 5, clone the branch to a temporary folder, set `RADARSENSE_DATA_DIR=D:\radarsense-data`, `docker compose up -d --build`: all healthy, stream check passes. Stop it with `docker compose down`.
- [ ] Start the stack from the repository; on the emulator tap Reset to defaults, stream, and see predictions and an action; the model update check works through 8080.
- [ ] `.venv\Scripts\python.exe -m pytest` and `ruff check .` pass.
- [ ] Update the Master Plan Doc (week 8 task 4; commit of the measurement) and give the user the push and merge commands.
