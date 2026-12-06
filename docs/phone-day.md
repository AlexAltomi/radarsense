# Phone day: the one latency measurement on a real phone

The emulator gives the functional result. The borrowed phone gives one number the emulator cannot: how long the
classifier takes on a real CPU. Do this once, in Week 11, and write the result into the report with the commit and the
model version.

## Before the phone arrives (do once)

- `docker compose up -d` and check <http://127.0.0.1:8080/dashboard> opens.
- `cd android; .\gradlew.bat installDebug` works on the emulator. The debug APK already contains the model
  (`assets/model_fp32.tflite`, `model_card.json`) and the `arm64-v8a` library, which a real phone needs.
- Note `git rev-parse --short HEAD` and the model version from Settings > Model. Both go next to the number.

## With the phone

1. On the phone: Settings > About > tap Build number 7 times, then Developer options > USB debugging on.
2. Plug in the cable, accept the prompt on the phone. `adb devices` must list exactly one phone and, if the emulator
   is also running, pass `-s <phone serial>` to every adb command below or close the emulator first.
3. Install: `cd android; .\gradlew.bat installDebug` (installs on every connected device) or
   `adb -s <serial> install -r app\build\outputs\apk\debug\app-debug.apk`.
4. Let the phone reach the Docker stack over the cable: `adb -s <serial> reverse tcp:8080 tcp:8080`.
   The stack listens on `127.0.0.1` only and stays that way; nothing is opened to the network.
5. In the app, Connect > Server URL: `ws://127.0.0.1:8080/ws/stream`. Plain text is allowed only for `10.0.2.2`,
   `127.0.0.1` and `localhost` (`tests/test_network_security_config.py` guards this).
6. User: **Any (validation users)**. Never the test users; they are evaluated once, in the evaluation step.
7. Press Start and let it replay for about 3 minutes (at least 512 windows, or press Stop; a batch is sent when the
   stream ends or the app is closed). Keep the screen on and the phone out of a case, so heat is not a variable.
8. Close the app. Read the result on the dashboard or with the `docker compose exec api ...` query in the README.

## What to write down

- Phone model and Android version, the commit, the model version, fp32 or INT8.
- Median and 95th percentile latency of the batch(es), the number of windows, and whether any were skipped (busy).
- Latency here is the arrival of a window's last frame to the classifier's result, for every window. The "Reacted
  in" figure on the Live screen is the last fire only, so the two differ; report the dashboard figure.

## Afterwards

- `adb -s <serial> reverse --remove-all` and uninstall the borrowed app if the phone's owner wants it back clean.
- The emulator keeps its saved server URL. If you used the emulator with `adb reverse`, press Reset to defaults in
  Settings to go back to `ws://10.0.2.2:8080/ws/stream`.
- Replace the [Guessing] latency target in the plan with the measured number.
