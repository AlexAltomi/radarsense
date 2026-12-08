# Robustness: fast, slow and wrist gestures

This is the HEADLINE number (test users, evaluated once).

Commit `87d49cb5ef6b8a07a3f1c6911aa11e46bd1c9d1a` · constants from commit `c6381f842ddecdbe1b6b428bd5c05ae3e63d9be7`.
Checkpoint `training\checkpoints\cnn-v1-e12\best.pt`, sha256 `f454098121ae29d3c404d14ce2b3c59cd335d424614a5a2ac9f5bbfbe06c298d`, model `cnn-v1`.
Users: user10, user12. Recordings per member: all.
Windows: 32 frames, stride 4, the training window rule. PyTorch float32 on the DSP output, not the app's uint8 path.
Test users are included.

## Summary

| Group | Recordings | Skipped | Windows | Accuracy | Macro-F1 |
|---|---|---|---|---|---|
| fast | 2000 | 0 | 16216 | 0.8847 | 0.8249 |
| slow | 2017 | 0 | 9804 | 0.6317 | 0.5291 |
| wrist | 2000 | 0 | 13373 | 0.5046 | 0.4465 |
| all | 6017 | 0 | 39393 | 0.6927 | 0.6316 |

The macro-F1 averages over the classes that occur in the group.

## Recall per class

| Group | 0 none | 1 label1 | 2 label2 | 3 label3 | 4 label6 | 5 label7 |
|---|---|---|---|---|---|---|
| fast | 0.997 | 0.843 | 0.933 | 0.406 | 0.746 | 0.828 |
| slow | 0.643 | 1.000 | 0.634 | 0.807 | 0.543 | 0.006 |
| wrist | 0.547 | 0.972 | 0.423 | 0.688 | 0.132 | 0.108 |
| all | 0.769 | 0.921 | 0.670 | 0.629 | 0.484 | 0.389 |

## Members

| Member | Recordings | Skipped | Windows |
|---|---|---|---|
| user10_e1_fast | 1000 | 0 | 7951 |
| user10_e1_slow | 1017 | 0 | 4192 |
| user10_e1_wrist | 1000 | 0 | 5728 |
| user12_e1_fast | 1000 | 0 | 8265 |
| user12_e1_slow | 1000 | 0 | 5612 |
| user12_e1_wrist | 1000 | 0 | 7645 |

## Confusion matrix (all groups, rows = true class)

| true \ predicted | none | label1 | label2 | label3 | label6 | label7 |
|---|---|---|---|---|---|---|
| 0 none | 15178 | 3330 | 325 | 474 | 378 | 56 |
| 1 label1 | 169 | 3205 | 0 | 101 | 3 | 1 |
| 2 label2 | 270 | 404 | 2870 | 735 | 4 | 0 |
| 3 label3 | 938 | 591 | 10 | 2645 | 23 | 0 |
| 4 label6 | 91 | 1569 | 0 | 91 | 2048 | 435 |
| 5 label7 | 188 | 1740 | 0 | 5 | 174 | 1342 |
