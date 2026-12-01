# False triggers on background (offline)

Commit `a98aa2738401c5c6f2abe79566a73983ffe1d4e9` · cache `4ecddb8cb8697e2d`.
Model `cnn-v1-e12-fp16`, sha256 `5b1da9b1efb2a1a9a5046568ae95821c5fcca2bd300695857b51e1447cf219c9`.
Detector: threshold 0.8, 2 in a row, cooldown 600 ms. Test users are not loaded.

| Group | Runs | Windows | Fires | Per min classified | Per min, windows that can fire | Per min of stream |
|---|---|---|---|---|---|---|
| All validation users | 1959 | 7523 | 13 | 0.86 | 1.16 | 0.29 |
| user3 | 967 | 3463 | 10 | 1.43 | 1.98 | 0.47 |
| user5 | 992 | 4060 | 3 | 0.37 | 0.48 | 0.13 |
| Runs before the gesture | 348 | 809 | 4 | 2.45 | 4.30 | 0.59 |
| Runs after the gesture | 1611 | 6714 | 9 | 0.66 | 0.87 | 0.24 |

Fires by class: label1 0, label2 2, label3 3, label6 8, label7 0

"Background" means frames of gesture recordings at least 20 frames before or 10 frames after the labelled gesture. There are no recordings without a gesture. Every usable run is counted once. The replay server draws from these runs at random.
