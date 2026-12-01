# Dashboard: design

Status: approved on 1 Dec 2026 (with option 1 below). Week 8, tasks 3 and 4.

## Why

The Week 8 check needs one page that shows how the models and the app are doing. It is for the developer on this
computer and for the demo, not for users.

## What the page shows

Page `/dashboard` with three parts, in the order of the cut list (if behind, drop the charts and keep the tables):

1. **Model versions**: a table of the registered versions (version, size, validation macro-F1, registered at).
2. **Confusion matrix** of the chosen version (the newest by default): rows are the true class, columns the predicted
   class, with counts and a colour scale. It is headed "validation users user3 and user5, 1000 windows. Not the final
   test." A version whose card has no matrix shows "this card has no confusion matrix".
3. **Latency over time**: p50 and p95 of the newest batches as a line chart, and a table of totals per model version
   (batches, windows classified, fires). A line chart of batch percentiles is not a percentile of all windows, and the
   page says so.

## API

- `GET /api/models` (new): the registered versions, newest first, each as the existing "latest" answer
  (`version`, `sha256`, `size_bytes`, `test_macro_f1`, `created_at`, `card`).
- `GET /api/metrics/summary` (new, option A): `{"batches": [...], "totals": [...]}`. `batches` are the newest 200 as
  `received_at`, `model_version`, `latency_p50_ms`, `latency_p95_ms`, `n_predictions`, `n_gestures`, oldest first.
  `totals` has one entry per model version with batches, windows and fires. The device name is not returned and no
  raw row is read out.
- `GET /dashboard` serves one HTML file; `GET /dashboard/chart.umd.js` serves Chart.js from the repository, so the page
  works offline. Caddy sends `/dashboard*` to the API.
- All new routes are GET, need no token and, like the rest of the API, are published on `127.0.0.1` only.

## Safety

- The text of the page comes from data that any program on this computer can send. The script writes values only with
  `textContent` and canvas drawing, never as HTML, and the page carries `Content-Security-Policy: default-src 'self'`.
- The matrix is read from the model card. The test users are never involved: the card holds validation numbers only.

## Approaches

- **A (chosen)**: a static page that reads the two JSON endpoints and draws with Chart.js. Simple, testable on the API
  side.
- B: the API builds the page on the server. No new JSON, but the data and the page are tangled and harder to test.
- C: no Chart.js, hand-drawn SVG. No dependency, but more code to write.

## Not in this change

No login, no editing, no device or per-user view, no export, no live updating (reload the page).

## Open points

- Chart.js is a MIT-licensed file (about 200 KB) that goes into `backend/api/app/static/`, with its licence text.
- The registered `cnn-v1-e12-fp16` has the old card without a matrix. Registering again needs either removing that
  row from the local registry or a new version name. The page works without it. Decided: leave it; the final model of
  Weeks 9 to 10 carries a matrix.
- Chart.js 4.6.2, `dist/chart.umd.js`, SHA-256 `6dfb08548aaa3dd2792d8614d087f2f9c69be841b2e21127ccf400f9c66e9619`,
  taken from the npm package. Git must not change its line endings (`-text` in `.gitattributes`).

## Done when

Tests for the two endpoints and the static routes pass, and in a browser on the Docker stack `http://127.0.0.1:8080/dashboard`
shows the three parts with real data from an emulator run.
