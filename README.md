# RadarSense v1

RadarSense is an Android app that recognizes five hand gestures, and the absence of a gesture, from recordings of a
60 GHz FMCW (frequency-modulated continuous-wave) radar, and turns each recognized gesture into an action: change a
slide, play or pause, switch the lights on or off.

The app does not use radar hardware. A replay server streams recorded radar frames from a public dataset at 33 frames
per second, and the app classifies them on the device with a small CNN (LiteRT). It is a solo lab project for Software
Development at the Politehnica University of Timișoara (UPT), 2026, built with a budget of €0.

The rules, dataset facts and specifications that the code follows are collected in
[docs/project-rules.md](docs/project-rules.md).

## Contents

- [Screenshots](#screenshots)
- [Architecture](#architecture)
- [Results](#results)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Data pipeline](#data-pipeline)
- [Training, export and evaluation](#training-export-and-evaluation)
- [Starting the servers](#starting-the-servers)
- [Model registry](#model-registry)
- [Metrics](#metrics)
- [Dashboard](#dashboard)
- [Running the checks](#running-the-checks)
- [Android notes](#android-notes)
- [Android tests](#android-tests)
- [Continuous integration](#continuous-integration)
- [Dataset credit and licence](#dataset-credit-and-licence)

## Screenshots

The app on the Android Emulator, streaming the validation users.

<table>
  <tr>
    <td align="center"><img src="docs/screenshots/connect-streaming.png" width="180" alt="Connect screen while streaming"><br>Connect</td>
    <td align="center"><img src="docs/screenshots/live-1.png" width="180" alt="Live screen with the heatmap, the fired gesture and the prediction"><br>Live</td>
    <td align="center"><img src="docs/screenshots/actions.png" width="180" alt="Actions screen with slides, playback and lights"><br>Actions</td>
    <td align="center"><img src="docs/screenshots/history.png" width="180" alt="History screen with saved gestures"><br>History</td>
    <td align="center"><img src="docs/screenshots/settings-1.png" width="180" alt="Settings screen"><br>Settings</td>
  </tr>
</table>

| Screen | What it does |
|---|---|
| Connect | Chooses the replay source: server address, user (training or validation users only) and gesture. Start and Stop. |
| Live | Shows the newest range-Doppler frame as a heatmap, the gesture that fired, the gesture the recording really contains, the current prediction with its confidence, and the frame rate. |
| Actions | Five slides, a play/pause button and two lights that the fired gestures control. Each action shows the gesture that triggers it. |
| History | Every fired gesture, saved with its confidence, latency, model version and the expected gesture, grouped by day and filterable. |
| Settings | Server address, confidence threshold, cooldown, the gesture-to-action table, the model card with "Check for model update", and the dataset credit. |

The [dashboard](#dashboard) in the browser shows the registered models, the validation confusion matrix and the
latency the app reports ([screenshot](docs/screenshots/dashboard.png)).

## Architecture

![RadarSense architecture: the dataset is prepared offline, a Docker Compose stack (Caddy, replay server, API with dashboard) streams frames to the Android app, which classifies them and fires actions](docs/architecture.svg)

The dataset is prepared once, offline, into a cache of 3 x 32 x 32 frames and into exported models. The Docker
Compose stack serves them on port 8080 of this computer: the replay server streams the frames at 33 per second over
a WebSocket, and the API keeps the model registry and the metrics. The app keeps the last 32 frames, classifies a
window every 4 frames, and a detector turns the classifier output into a fired gesture, which is dispatched as an
action and logged.

One frame on its way through the system:

1. A raw frame of the dataset holds 3 antennas x 32 chirps x 64 samples.
2. `dsp/radarsense_dsp/frames.py` turns it into a 3 x 32 x 32 image: channel 0 is the range-Doppler magnitude, and
   channels 1 and 2 are the angle of arrival on two antenna pairs.
3. The replay server encodes it to 3,072 bytes of uint8, adds a 16-byte header (sequence number, server time, true
   label, flags) and sends it every 1/33 s.
4. The app checks the frame, keeps the newest 32 in a buffer, and every 4 frames runs the classifier on the window
   (about 0.97 s of radar data). The detector fires when two predictions in a row agree with a confidence of at least
   0.8, then waits 600 ms and for one "no gesture" prediction before it can fire again.

The wire format, the WebSocket protocol and the detector rules are specified in
[docs/project-rules.md](docs/project-rules.md).

## Results

Every number below is stamped with the git commit and the model version in its results file. The model is
`cnn-v1-e12` (65,286 parameters). The test users user10 and user12 were evaluated once, on 7 and 8 December 2026,
after the model, the detector settings and the code were frozen (`training/results/freeze.json`).

| Measure | Result | Target | Source |
|---|---|---|---|
| Macro-F1 on the unseen test users, FP32 | **0.8664** (accuracy 0.9056) | above 0.894 (the baseline) | [test-eval.md](training/results/test-eval.md) |
| Per test user | user10 0.9594, user12 0.7610 | | [test-eval.md](training/results/test-eval.md) |
| Weight-only INT8 against FP32 | 0.8658, 0.06 points lower | at most 1 point lower | [test-eval.md](training/results/test-eval.md) |
| Robustness on the test users (macro-F1) | fast 0.8249, slow 0.5291, wrist 0.4465 | reported | [robustness-test-users.md](training/results/robustness-test-users.md) |
| False triggers on validation background | 0.86 per classified minute | at most 1 per minute | [false-triggers-cnn-v1-e12-fp16.md](training/results/false-triggers-cnn-v1-e12-fp16.md) |
| Model size | FP32 263 KB (in the app), weight-only INT8 77 KB | at most 1 MB | [export-cnn-v1-e12.md](training/results/export-cnn-v1-e12.md) |
| Validation macro-F1 (1,000 balanced windows) | 0.9308 | | [export-cnn-v1-e12.md](training/results/export-cnn-v1-e12.md) |
| Baseline (logistic regression on 30 features), validation | 0.8937 | | [baseline.md](training/results/baseline.md) |

The accuracy target was not met. The target was not changed after the result, and the test users were not evaluated
again. Most of the gap comes from one of the two test users and from the two gestures on antenna axis B (label6 and
label7). Slow and wrist gestures are a known limitation: the model was trained on nominal recordings only.

## Quick start

On Windows, with the dataset already processed into `D:\radarsense-data` (see "Setup" and "Data pipeline"):

1. Create the environment: `py -3.12 -m venv .venv`, then install `requirements.txt` (see "Setup").
2. Start the servers: set `$env:RADARSENSE_DATA_DIR = "D:\radarsense-data"` and run `docker compose up --build`
   (see "Starting the servers").
3. Start an Android emulator and run the app from Android Studio.
4. On the Connect screen keep the address `ws://10.0.2.2:8080/ws/stream` and press Start. The Live screen shows the
   heatmap, the expected gesture from the recording and the gesture the model predicts.
5. Open <http://127.0.0.1:8080/dashboard> to see the models and the latency of the batches the app sent.

If the emulator cannot reach the servers, run `adb reverse tcp:8080 tcp:8080` and use the address
`ws://127.0.0.1:8080/ws/stream` instead.

## Repository layout

| Folder | Content |
|---|---|
| `dsp/` | The `radarsense_dsp` package: streaming access to the dataset, signal processing, the cache builder, and the training windows and class map. Its tests are in `dsp/tests`. |
| `training/` | Dataset inspection, normalization constants, cache build, baseline, the `cnn-v1` model, training, export to LiteRT, model registration, freeze and the final evaluations. The frozen user split is `training/splits.json`, the dataset description is `training/dataset_inventory.md`, and every reported result is in `training/results/`. |
| `backend/` | The replay server (`replay`), the API with the dashboard (`api`) and the reverse proxy (`caddy`). |
| `android/` | The Android app (package `com.radarsense.app`). Plain Kotlin logic is in `domain/`, network, model and storage code in `data/`, and the screens and design system in `ui/`. |
| `scripts/` | The git pre-commit hook and `make_parity_subset.py` (data for the Android parity test). |
| `tests/` | Repository-level tests: the CI workflow rules, this README, the app icons, the network security config and the replay choices. |
| `docs/` | The project rules, the architecture picture, the phone latency procedure and the screenshots. |
| `data/` | A junction to `D:\radarsense-data`, which holds the dataset, the processed cache, the models and the API database. It is ignored by git. |

## Setup

The project uses Python 3.12 on Windows. All commands run from the repository root.

```
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
cp scripts/pre-commit .git/hooks/pre-commit
```

The last line installs a git hook that blocks a commit when ruff or the tests fail.

The dataset (see "Dataset credit and licence") is one 36.5 GB zip file. Download it to `D:\radarsense-data`, check its
MD5 (`certutil -hashfile D:\radarsense-data\radar_dataset.zip MD5` must give `d63a9645f27ebded613807b674bba63a`), and
create the junction `data` that points to that folder (`cmd /c mklink /J data D:\radarsense-data`).

Training the CNN (`training/train.py`, `training/eval.py`) also needs PyTorch with CUDA and TensorBoard. These live in a
separate file so that the root requirements, which servers and CI may use, stay small:

```
.venv\Scripts\python.exe -m pip install -r training/requirements.txt
```

The export and evaluation scripts that run LiteRT models (`export_check.py`, `false_triggers.py`, `final_eval.py`)
run in a second environment, `.venv-export`, with `ai-edge-litert` and PyTorch.

For the app: Android Studio with its bundled JDK, the Android SDK and an emulator (Device Manager, "Medium Phone",
API 37). Open the `android` folder in Android Studio.

## Data pipeline

The dataset has one `.npz` member per user, session and recording type. The code streams it one recording at a time
and never extracts it. Each raw radar frame has 3 antennas, 32 chirps and 64 samples.

1. `training/compute_constants.py` computes the dB range of channel 0 from the train users, with equal weight per user,
   and writes `dsp/radarsense_dsp/constants.json` (24.38 to 62.35 dB).
2. `training/build_cache.py --nominal-only` turns every frame into an image of 3 channels of 32 by 32 values. It applies
   a Hann-windowed FFT along the samples to find the range, and a second one along the chirps to find the Doppler
   speed, which gives a range-Doppler map. The first channel holds the magnitude of that map in dB, clipped to the fixed
   range and scaled to 0 to 1. The other two channels hold the sine of the phase difference between two antenna pairs,
   which depends on the direction of the movement, multiplied by the first channel. The images are stored as float16
   in `data/processed`, together with an `index.json` that records the status of every member and checks that each
   recording contains exactly one contiguous gesture. The build can be resumed and never includes the test users.
3. `radarsense_dsp.windows` cuts every recording into windows of 32 frames, one every 4 frames, and labels each window
   as a gesture, as no gesture, or excludes it when it overlaps a gesture only partly.
4. `training/baseline.py` computes 30 hand-crafted features for these windows, trains a logistic regression and a
   random forest on the train users, evaluates them on the validation users and writes `training/results/baseline.md`.

The user split is frozen: train user1, 2, 4, 6, 7, 8, 9 and 11, validation user3 and 5, test user10 and 12. The loader
refuses the test users unless the environment variable `RADARSENSE_ALLOW_TEST=1` is set, which only the one-time final
evaluations do.

## Training, export and evaluation

```
.venv\Scripts\python.exe training/train.py --seed 0 --max-epochs 12 --run-name cnn-v1-e12
.venv\Scripts\python.exe training/eval.py --checkpoint training/checkpoints/cnn-v1-e12/best.pt
```

Training draws the same number of windows from every train user per epoch, with equal shares for the five gestures and
twice a share for "no gesture". The augmentations are a frame shift of up to 3 frames, a gain of up to 3 dB and small
noise; there is no mirroring, because mirroring swaps opposite gestures. Runs are written to `training/runs/` and
checkpoints to `training/checkpoints/` (both ignored by git). `training/summarize_runs.py` collects the runs into
`training/results/cnn-seeds.md`.

The export to LiteRT has three steps, because the converter has no Windows build:

1. `training/export_prepare.py --checkpoint training/checkpoints/cnn-v1-e12/best.pt` (Windows) writes
   `data/models/cnn-v1-e12/` with the checkpoint and the calibration and evaluation windows.
2. `training/convert_litert.py` runs in Google Colab and writes the FP32, weight-only INT8 and FP16 `.tflite` files.
   The steps are in the script's docstring.
3. `.venv-export\Scripts\python.exe training/export_check.py --dir data/models/cnn-v1-e12` compares every file with
   PyTorch, refuses an INT8 file that does not really store 8-bit weights (`training/int8_check.py`) and writes
   `model_card.json` and `golden.npz`.

The app bundles `model_fp32.tflite` and `model_card.json` in `android/app/src/main/assets`.

The final evaluation runs once. `training/freeze.py write --model-dir data\models\cnn-v1-e12` pins the model, the
detector settings, the split and the code. `training/final_eval.py` (with `--dry-run` first, on the validation users)
and `training/robustness.py --final` refuse to run unless the freeze still matches, and they never overwrite a result.
Run them with `$env:PYTHONPATH = "dsp;backend\replay;training"`; the details are in each script's docstring.

## Starting the servers

Docker Compose runs the replay server, the API and Caddy, which serves both on port 8080 of this computer only.

```
docker compose up --build
```

The data folder is `./data` unless `RADARSENSE_DATA_DIR` names another one. A fresh clone has no data, so point it at
the folder that already holds it:

```
$env:RADARSENSE_DATA_DIR = "D:\radarsense-data"
docker compose up --build
```

It must hold `processed` (the cache built from the dataset, see above), and it receives `models` and `db`. Without the
cache the replay server stops with "No usable recordings", and only the API works. `docker compose down` stops
everything.

To register models through this stack, copy `.env.example` to `.env` in the repository root and set
`RADARSENSE_UPLOAD_TOKEN` to a long random token before starting. Git ignores `.env` and no image contains it. With no
token, uploads are refused.

Check the stream with:

```
$env:PYTHONPATH = "dsp;backend\replay"
.venv\Scripts\python.exe -m replay.check --url ws://127.0.0.1:8080/ws/stream --seconds 60
```

It passes at 32 frames per second or more with no missing frame.

If Caddy cannot use port 8080, stop whatever else listens there, for example an API started without Docker.

Without Docker, start the replay server in its own PowerShell terminal from the repository root and use port 8001 in
the app's address (`ws://10.0.2.2:8001/ws/stream`):

```
$env:PYTHONPATH = "dsp;backend\replay"
.venv\Scripts\python.exe -m uvicorn replay.main:app --port 8001
```

## Model registry

The API keeps the exported models, so that the app can later download a newer one.

1. Choose a long random upload token. With Docker, put it in `.env` (see "Starting the servers") and skip to step 2.
   Without Docker, start the API from the repository root in its own PowerShell terminal:
   ```
   $env:PYTHONPATH = "backend\api"
   $env:RADARSENSE_UPLOAD_TOKEN = "<your token>"
   .venv\Scripts\python.exe -m uvicorn app.main:app --port 8080
   ```
2. In a second terminal, with the same token set, register an exported model:
   ```
   $env:RADARSENSE_UPLOAD_TOKEN = "<your token>"
   .venv\Scripts\python.exe training/register_model.py --dir data/models/cnn-v1-e12
   ```
3. To try the update in the app, register the float16 file of the same checkpoint as a second version, then tap
   "Check for model update" on the Settings screen. The app uses the new model from the next stream.
   ```
   .venv\Scripts\python.exe training/register_model.py --dir data/models/cnn-v1-e12 --variant fp16
   ```
   It is the same trained model in a smaller file, not a better one.

The app expects the API at `http://10.0.2.2:8080`. It switches models only if the classes in the card match, the size
and SHA-256 match the download and the model loads.

`GET /api/models/latest` describes the model that was registered last, and `GET /api/models/<version>/file`
downloads it. Model files go to `data/models/registry` and the database to `data/db/api.db`
(`RADARSENSE_MODELS_DIR` and `RADARSENSE_DB_PATH` change this when the API runs without Docker).

Uploads need the token and are refused when none is set. The API listens on `127.0.0.1` only, which the emulator
reaches as `10.0.2.2`. It uses plain HTTP and the models are not signed: the SHA-256 finds a damaged download, but
it does not protect against someone who controls the server or the connection. Do not expose it to a network.

## Metrics

While it streams, the app sends one small batch to `POST /api/metrics` once 60 seconds have passed since the first
window of the batch (checked when a window is classified), after 512 classified windows and when the stream ends or
the app is closed: the device name, the model version, the median and 95th percentile latency, the number of
classified windows and the number of fired gestures. Here latency runs from the arrival of a window's last frame to
the classifier's result, for every window; the Live screen shows it only for the last fire, so the two differ. No
token is needed, there is no retry (a batch is lost if the API is down) and only the newest 10000 rows are kept.
These are operating figures, not the evaluation numbers of the report.

To read the newest rows from the Docker stack, after the first batch has arrived (the table is created then):

```
docker compose exec api python -c "import sqlite3; [print(r) for r in sqlite3.connect('/data/db/api.db').execute('SELECT * FROM metrics ORDER BY id DESC LIMIT 10')]"
```

The latency on a real phone is measured with the procedure in [docs/phone-day.md](docs/phone-day.md).

## Dashboard

With the Docker stack running, open <http://127.0.0.1:8080/dashboard> in a browser on this computer. It shows the
registered model versions, the confusion matrix of the chosen version and the latency of the batches the app sent.
Reload to refresh. The matrix comes from the model card and is for the validation users only; a card made before
`training/add_confusion.py` has none and says so. The page reads `GET /api/models` and `GET /api/metrics/summary`
(no token, no device names). Chart.js 4.6.2 (MIT) is kept in `backend/api/app/static`, so the page needs no internet.

To add the matrix to the card of an exported model that has none (validation users only, the model files are not
touched), then register it as a new version:

```
$env:PYTHONPATH = "dsp;backend\replay;training"
.venv\Scripts\python.exe training\add_confusion.py --dir data\models\cnn-v1-e12
```

## Running the checks

```
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check .
pyright
```

The tests use small synthetic data and do not need the dataset. Pyright is installed globally with
`npm install -g pyright`, and its settings are in `pyrightconfig.json`.

## Android notes

- The app needs Android 8.0 (API 26) or newer. It is compiled against API 37 and targets API 34.
- targetSdk = 34 on purpose: apps targeting API 37+ are blocked from local-network
  addresses (ACCESS_LOCAL_NETWORK, Android 17), and the replay server is reached
  over the local network. Revisit only if the app ever needs to target 37+.
- Plain `ws://` and `http://` are allowed only for `10.0.2.2`, `127.0.0.1` and `localhost`
  (`res/xml/network_security_config.xml`). Any other server must use `wss://`.
- The inference runs on the device with LiteRT, never on the main thread. A window that comes due while the classifier
  is still busy is skipped and counted, never queued.
- On the command line, set `JAVA_HOME` to the Android Studio JDK first:
  `$env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr"`.

To watch the replay stream on the emulator:

1. Start the servers with `docker compose up` (see "Starting the servers").
2. Start the emulator and run the app from Android Studio.
3. On the Connect screen, keep the default URL `ws://10.0.2.2:8080/ws/stream` and press Start. An app that saved an
   older address keeps it until you tap Reset to defaults on the Settings screen. The Live screen then shows channel 0
   as a heatmap, the expected class from the frame header, and the measured frame rate (about 33 fps).

## Android tests

All commands run in the `android` folder, with `JAVA_HOME` set to the Android Studio JDK
(`$env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr"`).

Unit tests run on the laptop and need no emulator. CI runs them too:

```
.\gradlew.bat testDebugUnitTest
```

Instrumented tests run on a running emulator and are not part of CI, which has no emulator. Build and install the app
and its tests, then run them:

```
.\gradlew.bat installDebug installDebugAndroidTest
adb shell am instrument -w com.radarsense.app.test/androidx.test.runner.AndroidJUnitRunner
```

- `LiveScreenTest` checks the Live screen with a fake state and fake frames, so it needs no server and no data.
- `ClassifierParityTest` checks that the app gives the same logits as the Python float32 model. It needs the parity
  data, which is made from the validation users and is not in the repository. On the laptop make it and push it to the
  app's files folder:

  ```
  .venv\Scripts\python.exe scripts\make_parity_subset.py --all
  adb push data\models\cnn-v1-e12\parity\. /sdcard/Android/data/com.radarsense.app/files/
  ```

  `--all` writes the 1,000 validation windows (98 MB). Without it the script writes 48 windows. The result is printed
  in the log as `parity: <n> windows, worst logit difference ..., top-1 disagreements ...`
  (`adb logcat -d -s System.out`). The test fails if one top-1 answer differs or a logit differs by 0.001 or more.

## Continuous integration

Every pull request and every push to `main` runs `.github/workflows/ci.yml` on GitHub. It needs no secrets and no
dataset. Three jobs run side by side:

- `python`: `ruff check .` and the whole `pytest` suite, with the CPU build of PyTorch (`requirements-ci.txt`).
- `docker`: builds the replay and API images, starts the API and waits until it reports healthy.
- `android`: unit tests and `assembleDebug`. The debug APK and the lint report are kept on the run page as downloads.
  A lint error fails the job; lint warnings do not.

The same checks on this computer (the Android steps need `JAVA_HOME` set to the Android Studio JDK):

```
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m pytest -q
docker compose build
cd android; .\gradlew.bat testDebugUnitTest assembleDebug lintDebug
```

`tests/test_ci_workflow.py` pins the safety rules of the workflow (read-only token, no secrets, no
`pull_request_target`, a failing unit test fails the job).

Branches are named `feat/...` or `exp/...` and are merged into `main` by pull request with a merge commit, not a
squash, so that the commits recorded next to the results stay valid.

## Dataset credit and licence

The recordings come from the Frame-Labeled 60 GHz FMCW Radar Gesture Dataset, recorded with an Infineon XENSIV
BGT60TR13C radar sensor:

> Seifi, S., Sukianto, T., & Carbonelli, C. (2025). *Frame-Labeled 60 GHz FMCW Radar Gesture Dataset* (v1) [Data set].
> Zenodo. <https://doi.org/10.5281/zenodo.15178095>

It is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0,
<https://creativecommons.org/licenses/by/4.0/>). The dataset is not included in this repository, and it is not
redistributed by it. Changes were made: this project turns the raw radar frames into range-Doppler images, cuts the
recordings into windows of 32 frames and uses the frame labels to label those windows. The dataset authors do not
endorse this project. The app's Settings screen has a short credit under "About" (the dataset name, the authors, the
licence and the DOI).

The gesture names of the label values are not documented by the dataset. The app therefore uses neutral names
(label1, label2, label3, label6, label7) and shows the action each one triggers.

Chart.js is used under the MIT licence (`backend/api/app/static/chart.LICENSE.md`).
