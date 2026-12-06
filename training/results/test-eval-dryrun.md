# Test evaluation: DRY RUN on validation users, not a result

Commit `a0f9cedb05c43fad610602a8d9cb5ba55654758c`; model `cnn-v1-e12`.
No freeze (dry run).
Users: user3, user5. Nominal recordings only. Windows: 32 frames, stride 4, the training window rule.
Input: the float32 decode of the uint8 wire frames, as the app sees them.
INT8 file: weight-only INT8 with ai-edge-quantizer (float32 activations).

## Result

| model | accuracy | macro-F1 | size |
|---|---|---|---|
| pytorch | 0.9513 | 0.9422 | 264.5 KB |
| fp32 | 0.9513 | 0.9422 | 263.2 KB |
| int8 | 0.9507 | 0.9411 | 77.4 KB |
| fp16 | 0.9513 | 0.9422 | 137.7 KB |

- Target (Master Plan, row 2): macro-F1 above 0.894. FP32 tflite: 0.9422, so the target is MET.
- INT8 (weight-only) is 0.11 points below FP32 (limit 1): within the limit.
- Top-1 agreement: pytorch_vs_fp32 1.0000, pytorch_vs_int8 0.9983, fp32_vs_int8 0.9983.
- 14962 windows from 2000 recordings (0 skipped for having no single gesture span). Windows per class: none 7523, label1 1504, label2 1495, label3 1493, label6 1438, label7 1509.

## Macro-F1 per user

| user | pytorch | fp32 | int8 | fp16 |
|---|---|---|---|---|
| user3 | 0.9093 | 0.9093 | 0.9077 | 0.9094 |
| user5 | 0.9707 | 0.9707 | 0.9701 | 0.9707 |

## Recall per class

| class | pytorch | fp32 | int8 | fp16 |
|---|---|---|---|---|
| none | 0.961 | 0.961 | 0.960 | 0.961 |
| label1 | 0.986 | 0.986 | 0.984 | 0.985 |
| label2 | 0.981 | 0.981 | 0.981 | 0.981 |
| label3 | 0.926 | 0.926 | 0.926 | 0.926 |
| label6 | 0.815 | 0.815 | 0.814 | 0.816 |
| label7 | 0.995 | 0.995 | 0.995 | 0.995 |

## Confusion matrix, fp32

| true \ predicted | none | label1 | label2 | label3 | label6 | label7 |
|---|---|---|---|---|---|---|
| none | 7229 | 9 | 140 | 37 | 107 | 1 |
| label1 | 0 | 1483 | 0 | 1 | 0 | 20 |
| label2 | 24 | 0 | 1466 | 5 | 0 | 0 |
| label3 | 97 | 14 | 0 | 1382 | 0 | 0 |
| label6 | 141 | 55 | 0 | 0 | 1172 | 70 |
| label7 | 6 | 2 | 0 | 0 | 0 | 1501 |

## Confusion matrix, int8

| true \ predicted | none | label1 | label2 | label3 | label6 | label7 |
|---|---|---|---|---|---|---|
| none | 7225 | 9 | 138 | 38 | 112 | 1 |
| label1 | 0 | 1480 | 0 | 1 | 0 | 23 |
| label2 | 24 | 0 | 1466 | 5 | 0 | 0 |
| label3 | 95 | 16 | 0 | 1382 | 0 | 0 |
| label6 | 133 | 58 | 0 | 0 | 1171 | 76 |
| label7 | 6 | 2 | 0 | 0 | 0 | 1501 |
