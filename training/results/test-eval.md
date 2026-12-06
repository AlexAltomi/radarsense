# Test evaluation (evaluated once)

Commit `ba7a050fa81285483affd47721a142cb49ebcf8a`; model `cnn-v1-e12`.
Freeze: commit `26ff85ff6255a8819e61cbb83823af88a9a9343e`, frozen 2026-12-06T20:40:27Z.
Users: user10, user12. Nominal recordings only. Windows: 32 frames, stride 4, the training window rule.
Input: the float32 decode of the uint8 wire frames, as the app sees them.
INT8 file: weight-only INT8 with ai-edge-quantizer (float32 activations).

## Result

| model | accuracy | macro-F1 | size |
|---|---|---|---|
| pytorch | 0.9056 | 0.8664 | 264.5 KB |
| fp32 | 0.9056 | 0.8664 | 263.2 KB |
| int8 | 0.9049 | 0.8658 | 77.4 KB |
| fp16 | 0.9056 | 0.8665 | 137.7 KB |

- Target (Master Plan, row 2): macro-F1 above 0.894. FP32 tflite: 0.8664, so the target is NOT MET.
- INT8 (weight-only) is 0.06 points below FP32 (limit 1): within the limit.
- Top-1 agreement: pytorch_vs_fp32 1.0000, pytorch_vs_int8 0.9987, fp32_vs_int8 0.9987.
- 12008 windows from 2000 recordings (0 skipped for having no single gesture span). Windows per class: none 5424, label1 1338, label2 1311, label3 1307, label6 1321, label7 1307.

## Macro-F1 per user

| user | pytorch | fp32 | int8 | fp16 |
|---|---|---|---|---|
| user10 | 0.9594 | 0.9594 | 0.9588 | 0.9594 |
| user12 | 0.7610 | 0.7610 | 0.7605 | 0.7612 |

## Recall per class

| class | pytorch | fp32 | int8 | fp16 |
|---|---|---|---|---|
| none | 0.975 | 0.975 | 0.973 | 0.975 |
| label1 | 0.989 | 0.989 | 0.989 | 0.989 |
| label2 | 0.906 | 0.906 | 0.903 | 0.906 |
| label3 | 0.983 | 0.983 | 0.983 | 0.983 |
| label6 | 0.598 | 0.598 | 0.599 | 0.598 |
| label7 | 0.767 | 0.767 | 0.769 | 0.767 |

## Confusion matrix, fp32

| true \ predicted | none | label1 | label2 | label3 | label6 | label7 |
|---|---|---|---|---|---|---|
| none | 5286 | 39 | 19 | 21 | 56 | 3 |
| label1 | 15 | 1323 | 0 | 0 | 0 | 0 |
| label2 | 0 | 0 | 1188 | 123 | 0 | 0 |
| label3 | 14 | 3 | 2 | 1285 | 3 | 0 |
| label6 | 50 | 177 | 0 | 9 | 790 | 295 |
| label7 | 69 | 230 | 0 | 0 | 6 | 1002 |

## Confusion matrix, int8

| true \ predicted | none | label1 | label2 | label3 | label6 | label7 |
|---|---|---|---|---|---|---|
| none | 5278 | 40 | 19 | 22 | 62 | 3 |
| label1 | 15 | 1323 | 0 | 0 | 0 | 0 |
| label2 | 0 | 0 | 1184 | 127 | 0 | 0 |
| label3 | 14 | 3 | 2 | 1285 | 3 | 0 |
| label6 | 50 | 177 | 0 | 9 | 791 | 294 |
| label7 | 68 | 228 | 0 | 0 | 6 | 1005 |
