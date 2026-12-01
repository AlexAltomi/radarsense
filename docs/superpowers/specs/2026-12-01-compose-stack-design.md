# Docker Compose stack with Caddy: design

Date: 1 Dec 2026. Plan week 8. Status: approved on 1 Dec 2026.

## Why

Week 8 is done when `docker compose up` runs everything on a fresh clone and the false-trigger rate is measured.
The rate is measured. No Dockerfile, Compose file or Caddyfile exists yet.

## Approaches

- **A (chosen): the real processed cache is required.** One setting says where the data folder is. Nothing extra to
  build. A machine without the data can run the API but not the replay server.
- **B: also ship a small made-up demo cache.** A clean machine would replay with no download. It needs a generator,
  tests and a second mode, and the demo gestures would mean nothing to the model.

## What gets built

- `docker-compose.yml` at the root with three services:
  - `caddy` (`caddy:2`): the only published port, `127.0.0.1:8080`.
  - `replay` (`python:3.12-slim`, port 8001, internal): processed cache mounted read-only.
  - `api` (`python:3.12-slim`, port 8002, internal): `models` and `db` folders mounted.
- `backend/replay/Dockerfile` and `backend/api/Dockerfile`, both built from the repository root, because the replay
  server also needs `dsp/` and `training/splits.json`. Both run as a normal user, not root.
- One requirements file per image, with the same versions as `requirements.txt`.
- `.dockerignore`: data, virtual environments, `.git`, `android` and `.env` never reach a build.
- `backend/caddy/Caddyfile`: `/ws/*` to replay, `/api/*` to the API. The dashboard route comes with the dashboard.
- `GET /health` on the replay server, with a test. It answers only after the recording index is built.
- Health checks for `replay` and `api`.
- App: the default stream address becomes `ws://10.0.2.2:8080/ws/stream`.
- README: how to start the stack, set the data folder and run without Docker.

## Settings

- `RADARSENSE_DATA_DIR`: the data folder, default `./data`. It holds `processed`, `models` and `db`.
- `RADARSENSE_UPLOAD_TOKEN`: read from `.env`. Only the API container receives it. With no token the API refuses
  uploads, as now.
- The registered model and the database stay where they are on the laptop, so nothing has to be registered again.

## Rules that stay

Test users stay locked: `RADARSENSE_ALLOW_TEST` is not set in any container. The data is never copied into an image.

## Not in this change

Metrics upload, the dashboard, the CI Docker job (week 9), HTTPS, and any change to the stream or API messages.

## Risks, checked first

- `data` on this laptop is a junction. If Docker cannot mount through it, set `RADARSENSE_DATA_DIR` to the real folder.
- Reading the cache through a Windows mount may be too slow for 33 frames per second. This is measured before the
  rest is built.
- Drive C has 13 GB free and Docker stores its images there.

## Done when

1. The existing tests pass, with the new health test and the changed app default.
2. A fresh clone with `RADARSENSE_DATA_DIR` set starts with `docker compose up` and all health checks pass.
3. Through port 8080: `/api/health` answers, the registered model downloads with the right SHA-256, and the stream
   delivers at least 32 frames per second for one minute with no missing frame.
4. The emulator streams and classifies through port 8080.
