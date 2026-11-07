# Seeds: cnn-v1 and cnn-v1b over several seeds

This report was produced at commit `f0bdba7136d027eccb927a2cae4d6b818b6de490` · cache `4ecddb8cb8697e2d`.

All numbers are on the validation users user3 and user5 only; test users are never loaded. The F1 columns are the macro-F1 over the validation windows. The best epoch is chosen on the same validation users, so the best-epoch numbers are optimistic. The last-epoch and last-5-epoch numbers do not depend on that choice. A run ends early when the macro-F1 has not improved for 5 epochs, so "last" means the last epoch that was run. The per-user columns are accuracies of the best-epoch checkpoint (best) and of the last-epoch checkpoint (last).

cnn-v1 is the original recipe: a cosine schedule over 30 epochs and at most 30 epochs. cnn-v1b is the same model and settings with a cosine schedule over 15 epochs and at most 15 epochs. Each row is stamped with the commit and cache id of its training run and the model name.

For reference, the baseline macro-F1 values are baseline-lr-v1 0.8937 (single run, commit `3bec92ffb66af1d554748b3ffc0018242685e56e` · cache `4ecddb8cb8697e2d` · model `baseline-lr-v1`), baseline-rf-v1 0.8439 (single run, commit `3bec92ffb66af1d554748b3ffc0018242685e56e` · cache `4ecddb8cb8697e2d` · model `baseline-rf-v1`).

## cnn-v1

| seed | epochs run | best epoch | best F1 | last-epoch F1 | last-5 mean F1 | user3 (best) | user5 (best) | user3 (last) | user5 (last) | stamp |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 11 | 6 | 0.9610 | 0.9044 | 0.8985 | 0.9408 | 0.9906 | 0.8548 | 0.9887 | commit `cc86f514f3fc4860b16c4cefe8fc8c45fb45ef03` · cache `4ecddb8cb8697e2d` · model `cnn-v1` |
| 1 | 8 | 3 | 0.9384 | 0.8544 | 0.8459 | 0.8998 | 0.9932 | 0.7676 | 0.9867 | commit `cc86f514f3fc4860b16c4cefe8fc8c45fb45ef03` · cache `4ecddb8cb8697e2d` · model `cnn-v1` |
| 2 | 13 | 8 | 0.9240 | 0.8211 | 0.8432 | 0.8886 | 0.9933 | 0.8079 | 0.8401 | commit `cc86f514f3fc4860b16c4cefe8fc8c45fb45ef03` · cache `4ecddb8cb8697e2d` · model `cnn-v1` |
| mean over 3 seeds | | 5.7 | 0.9411 | 0.8600 | 0.8625 | 0.9097 | 0.9924 | 0.8101 | 0.9385 | commit `cc86f514f3fc4860b16c4cefe8fc8c45fb45ef03` · cache `4ecddb8cb8697e2d` · model `cnn-v1` |
| standard deviation over 3 seeds | | 2.5 | 0.0187 | 0.0419 | 0.0312 | 0.0275 | 0.0015 | 0.0437 | 0.0852 | commit `cc86f514f3fc4860b16c4cefe8fc8c45fb45ef03` · cache `4ecddb8cb8697e2d` · model `cnn-v1` |
| minimum | | 3.0 | 0.9240 | 0.8211 | 0.8432 | 0.8886 | 0.9906 | 0.7676 | 0.8401 | commit `cc86f514f3fc4860b16c4cefe8fc8c45fb45ef03` · cache `4ecddb8cb8697e2d` · model `cnn-v1` |
| maximum | | 8.0 | 0.9610 | 0.9044 | 0.8985 | 0.9408 | 0.9933 | 0.8548 | 0.9887 | commit `cc86f514f3fc4860b16c4cefe8fc8c45fb45ef03` · cache `4ecddb8cb8697e2d` · model `cnn-v1` |

## cnn-v1b

| seed | epochs run | best epoch | best F1 | last-epoch F1 | last-5 mean F1 | user3 (best) | user5 (best) | user3 (last) | user5 (last) | stamp |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 11 | 6 | 0.9399 | 0.9026 | 0.9079 | 0.9168 | 0.9863 | 0.8484 | 0.9935 | commit `cc86f514f3fc4860b16c4cefe8fc8c45fb45ef03` · cache `4ecddb8cb8697e2d` · model `cnn-v1b` |
| 1 | 8 | 3 | 0.9228 | 0.8941 | 0.8571 | 0.8881 | 0.9878 | 0.8779 | 0.9727 | commit `cc86f514f3fc4860b16c4cefe8fc8c45fb45ef03` · cache `4ecddb8cb8697e2d` · model `cnn-v1b` |
| 2 | 13 | 8 | 0.9312 | 0.8720 | 0.8754 | 0.8973 | 0.9900 | 0.8554 | 0.9497 | commit `cc86f514f3fc4860b16c4cefe8fc8c45fb45ef03` · cache `4ecddb8cb8697e2d` · model `cnn-v1b` |
| mean over 3 seeds | | 5.7 | 0.9313 | 0.8896 | 0.8801 | 0.9007 | 0.9880 | 0.8606 | 0.9720 | commit `cc86f514f3fc4860b16c4cefe8fc8c45fb45ef03` · cache `4ecddb8cb8697e2d` · model `cnn-v1b` |
| standard deviation over 3 seeds | | 2.5 | 0.0085 | 0.0158 | 0.0258 | 0.0147 | 0.0019 | 0.0154 | 0.0219 | commit `cc86f514f3fc4860b16c4cefe8fc8c45fb45ef03` · cache `4ecddb8cb8697e2d` · model `cnn-v1b` |
| minimum | | 3.0 | 0.9228 | 0.8720 | 0.8571 | 0.8881 | 0.9863 | 0.8484 | 0.9497 | commit `cc86f514f3fc4860b16c4cefe8fc8c45fb45ef03` · cache `4ecddb8cb8697e2d` · model `cnn-v1b` |
| maximum | | 8.0 | 0.9399 | 0.9026 | 0.9079 | 0.9168 | 0.9900 | 0.8779 | 0.9935 | commit `cc86f514f3fc4860b16c4cefe8fc8c45fb45ef03` · cache `4ecddb8cb8697e2d` · model `cnn-v1b` |
