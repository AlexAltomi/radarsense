# Metrics upload: design

Status: approved on 1 Dec 2026. Week 8, tasks 1 and 2.

## Why

The app sends small summaries of how classification is going, the API stores them, and the dashboard (next change) shows
them. These numbers are for monitoring. The latency figure in the report still comes from the planned phone run.

## Approaches

- **A (chosen):** `POST /api/metrics` needs no token and accepts only small, strictly checked data. Cheap and simple.
  Any program on this computer can send fake rows.
- B: the app stores the upload token and sends it. More work, the token could be read out of the app, and the same
  token would also allow model uploads.

## What is sent

One JSON object per batch:

| Field | Meaning | Accepted |
|---|---|---|
| `device` | Manufacturer and model name of the phone or emulator. No identifier. | 1 to 64 printable ASCII characters |
| `model_version` | From the model card | same rule as in the registry |
| `latency_p50_ms`, `latency_p95_ms` | Nearest-rank percentiles over the batch | 0 to 60000, p50 not above p95 |
| `n_predictions` | Windows classified in the batch | 1 to 100000 |
| `n_gestures` | Gestures fired in the batch | 0 to `n_predictions` |

Latency here is the time from the arrival of the frame that completes a window to the classifier's result, measured for
every classified window. The Live screen's latency is measured only when a gesture fires, so the two can differ.
Windows thrown away because the buffer was cleared are not counted.

## App

- A batch is sent every 60 seconds of streaming, when 512 windows have been collected, and when a stream ends.
  An empty batch is not sent.
- The collector is plain Kotlin in `domain`, with a preallocated array, so classifying a window allocates nothing.
- Sending runs on the IO dispatcher and never waits on, or for, the stream. A batch that cannot be sent is dropped:
  no retry and no queue.
- The address is the API address used by the model update (`http://10.0.2.2:8080`).

## API

- `POST /api/metrics` answers 201. The server sets `received_at`.
- Only this exact path is free of the token. Every other POST still needs it.
- `Content-Type` must be `application/json` (else 415), which stops a plain form post from a web page. It does not
  stop a DNS rebinding page, which could add fake rows (only 10000 are kept).
- The body must declare its length (else 411) and is at most 2 KB, counted as it arrives (else 413).
- Unknown fields, wrong types, values out of range, NaN and infinity are refused (422).
- Table `metrics` in the existing SQLite file: id, received_at, device, model_version, latency_p50_ms,
  latency_p95_ms, n_predictions, n_gestures. Only the newest 10000 rows are kept.

## Not in this change

Dashboard and its route, reading metrics back over HTTP, a switch in Settings, retries.

## Done when

1. New tests for the collector, the sending and the endpoint pass, together with all existing tests, including that
   `POST /api/models` still needs the token.
2. A stream of at least two minutes on the emulator produces rows in the database whose prediction and gesture counts
   add up to what the Live screen shows (windows thrown away at a buffer clear excepted).
3. With the API stopped, the app keeps streaming and classifying.
