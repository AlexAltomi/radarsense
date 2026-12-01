# Metrics upload Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:executing-plans (or subagent-driven-development) task by task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** the app sends classification summaries to `POST /api/metrics`, and the API stores them.

**Architecture:** a plain Kotlin collector fed by the inference coroutine produces summaries; an OkHttp sender posts them
on the IO dispatcher; the API validates them and writes a `metrics` table in the existing SQLite file.

**Tech Stack:** FastAPI, Pydantic 2, SQLite; Kotlin, coroutines, OkHttp, org.json.

**Spec:** `docs/superpowers/specs/2026-12-01-metrics-upload-design.md`

## Global Constraints

- Fields: `device`, `model_version`, `latency_p50_ms`, `latency_p95_ms`, `n_predictions`, `n_gestures`.
- A batch: every 60 s, at 512 windows, and when a stream ends. Never empty. No retry.
- Body at most 2048 bytes, `application/json` only, newest 10000 rows kept.
- Only the exact path `/api/metrics` is free of the token.
- No inference or network work on the main thread; classifying a window allocates nothing new; `domain` has no `android.*`.
- Python runs with `.venv\Scripts\python.exe`. The user commits and pushes; no co-author lines. Branch: `feat/metrics`.

## Review Focus

- A NaN or infinite number in the body: 422, not a 500 from the error reply (Task 1).
- A slow or dead API: classification continues, nothing crashes (Task 4).
- A stream stopped before the first window: nothing is sent (Task 4).
- An odd device name (non-ASCII, very long, blank): still accepted by the server (Task 3).
- A negative latency from a test clock or clock quirk: stored as 0, not refused (Task 2).

---

### Task 1: API endpoint and table

**Files:** Create `backend/api/app/metrics.py`, `backend/api/tests/test_metrics.py`; modify `backend/api/app/main.py`,
`backend/api/app/registry.py` (move `VERSION_PATTERN` here; `main.py` imports it).

**Interfaces:** `class Metrics(BaseModel)` (strict, `extra="forbid"`, `allow_inf_nan=False`; ranges as in the spec);
`class MetricsStore(db_path: Path, max_rows: int = 10000)` with `add(m: Metrics) -> None`;
`create_app(..., max_metric_rows: int = 10000)`. `POST /api/metrics` -> 201 `{"status": "stored"}`.

- [ ] Tests (client built like `test_models.py`; `GOOD` = device "Google sdk_gphone64", model_version "cnn-v1-e12-fp16",
  p50 40.5, p95 71.0, n_predictions 495, n_gestures 6):
  `test_a_batch_is_stored_without_a_token` (201; the row read with `sqlite3` equals GOOD and has `received_at`);
  `test_stored_even_when_no_upload_token_is_set` (token "" -> 201);
  `test_model_upload_still_needs_the_token` (`POST /api/models` -> 401; `POST /api/metrics/` is not 201);
  `test_bad_values_are_refused` parametrized -> 422: extra field, missing field, `n_predictions` 0 and 100001 and `true`
  and `"5"`, `n_gestures` > `n_predictions`, p50 > p95, latency -1 and 60001, device "" and 65 chars and "é",
  model_version "../x", body `[]`, not JSON;
  `test_nan_is_refused` (raw body with `NaN`, and with `Infinity` -> 422);
  `test_content_type_must_be_json` (`text/plain` -> 415); `test_a_large_body_is_refused` (3000 bytes -> 413);
  `test_length_must_be_declared` (iterator content -> 411);
  `test_only_the_newest_rows_are_kept` (`max_metric_rows=3`, 5 posts -> 3 rows, the newest).
- [ ] Run `.venv\Scripts\python.exe -m pytest backend\api -q`: new tests fail (404 or 401).
- [ ] Implement. The endpoint reads the raw body and calls `Metrics.model_validate_json`, answering a short 422 itself,
  so a refused NaN is never echoed into JSON; the SQLite write runs with `run_in_threadpool`. SQL is parameterized.
- [ ] Run again, plus `ruff check .`: pass. User commits: `git commit -m "API: metrics endpoint and table"`.

### Task 2: Collector

**Files:** Create `android/.../domain/Metrics.kt`, `android/app/src/test/java/com/radarsense/app/domain/MetricsCollectorTest.kt`.

**Interfaces:**
`data class MetricsSummary(val latencyP50Ms: Double, val latencyP95Ms: Double, val predictions: Int, val gestures: Int)`;
`class MetricsCollector(capacity: Int = 512, intervalNanos: Long = 60_000_000_000L)` with
`add(latencyMs: Double, fired: Boolean, nowNanos: Long): MetricsSummary?` (a summary when the batch is full or the
interval since its first sample has passed, then starts a new batch) and `flush(): MetricsSummary?` (null when empty).
Percentiles are nearest-rank: element `ceil(p * n) - 1` of the sorted values.

- [ ] Tests: `percentilesAreNearestRank` (latencies 1..20 -> p50 10.0, p95 19.0, flush); `countsFires`;
  `aFullBatchIsReturnedAndANewOneStarts` (capacity 3); `theIntervalClosesABatch` (interval 100: adds at 0 and 99 give
  null, at 100 give predictions 3); `emptyFlushIsNull`; `negativeLatencyBecomesZero`; `longLatencyIsCappedAt60000`.
- [ ] `gradlew.bat testDebugUnitTest`: fails to compile. Implement with a preallocated `DoubleArray`. Run: pass.

### Task 3: Sender and device name

**Files:** Add to `domain/Metrics.kt`; create `data/net/MetricsApi.kt`, `test/.../data/net/MetricsApiTest.kt`,
extend `MetricsCollectorTest.kt` for the name.

**Interfaces:** `data class MetricsReport(val device: String, val modelVersion: String, val summary: MetricsSummary)`;
`fun interface MetricsSink { suspend fun send(report: MetricsReport) }`; `object NoMetricsSink : MetricsSink`;
`fun deviceName(manufacturer: String?, model: String?): String` (printable ASCII only, at most 64, "unknown" if blank);
`class MetricsApi(baseUrl: String = ModelApi.DEFAULT_URL, client: OkHttpClient = <10 s call timeout>) : MetricsSink`,
throwing `IOException` unless the answer is successful.

- [ ] Tests with an interceptor as in `ModelApiTest`: URL `http://server:8080/api/metrics`, method POST, content type
  `application/json`, the six keys with their values; a 422 throws `IOException`. Names: ("Google","Pixel 8") ->
  "Google Pixel 8"; non-ASCII removed; 100 characters cut to 64; (null, "") -> "unknown".
- [ ] Red, implement, green.

### Task 4: Wire into the stream

**Files:** Modify `ui/stream/StreamViewModel.kt`, `MainActivity.kt`, `ui/stream/StreamViewModelTest.kt`.

**Interfaces:** `StreamViewModel(..., metrics: MetricsSink = NoMetricsSink, device: String = "unknown")`.

- [ ] Tests with a fake sink: `stoppingTheStreamSendsOneBatch` (two windows of gesture A, stop -> one report with
  predictions 2, gestures 1, modelVersion "test-model"); `noWindowNoBatch`; `aFailingSinkDoesNotStopClassification`
  (sink throws; the collector capacity or a stop/start makes it be called; later windows are still classified).
- [ ] Red. In `runInference`, after the stale-window check, add `(now - receivedAt) / 1e6` to a collector of this
  stream; flush it in a `finally`. Sending is `viewModelScope.launch(logDispatcher)` with every exception except
  cancellation swallowed, like `saveToHistory`. `MainActivity` passes `MetricsApi()` and
  `deviceName(Build.MANUFACTURER, Build.MODEL)`.
- [ ] `gradlew.bat testDebugUnitTest assembleDebug`: pass.

### Task 5: README and checks

- [ ] README: what is sent, when, that it needs no token and is lost if the API is down, how to read the table.
- [ ] `docker compose up -d --build`; install the app on the emulator; stream at least 2 minutes; Stop; sum
  `n_predictions` and `n_gestures` of the new rows and compare with "windows classified" and the fire count.
- [ ] `docker compose stop api`; stream: classification goes on; start the API again.
- [ ] Full pytest and ruff. User commits: `git commit -m "App: send classification metrics"`.
- [ ] After the merge: update the Master Plan Doc (Week 8 tasks 1 and 2).
