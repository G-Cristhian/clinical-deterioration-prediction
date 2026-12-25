# Model results

Models are ordered by validation ROC-AUC; final metrics use seed 0. Intervals are 95% percentile bootstrap intervals (1,000 resamples). PR-AUC is average precision. Seed variability uses population standard deviation.

| Model | Validation ROC-AUC | Test ROC-AUC (95% CI) | Test PR-AUC (95% CI) | Brier | Seed ROC-AUC mean ± SD | Seed PR-AUC mean ± SD | Threshold | Recall | Precision | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru | 0.910 | 0.890 (0.868–0.914) | 0.669 (0.609–0.727) | 0.064 | 0.891 ± 0.001 | 0.667 ± 0.002 | 0.117 | 0.818 | 0.396 | 0.824 | 0.534 |
| gradient_boosting | 0.909 | 0.903 (0.883–0.923) | 0.678 (0.619–0.735) | 0.064 | 0.903 ± 0.000 | 0.678 ± 0.000 | 0.086 | 0.822 | 0.388 | 0.817 | 0.527 |
| mlp | 0.906 | 0.884 (0.861–0.908) | 0.646 (0.586–0.706) | 0.067 | 0.887 ± 0.002 | 0.657 ± 0.008 | 0.120 | 0.806 | 0.383 | 0.817 | 0.519 |
| logistic_regression | 0.901 | 0.886 (0.861–0.911) | 0.650 (0.593–0.711) | 0.067 | 0.886 ± 0.000 | 0.650 ± 0.000 | 0.115 | 0.794 | 0.387 | 0.823 | 0.521 |

Neural probabilities use a sigmoid fitted on validation predictions. The constrained positive slope preserves ranking; the uncalibrated and calibrated test scores are shown below.

| Model | Brier before | Brier after | ROC-AUC before | ROC-AUC after |
|---|---:|---:|---:|---:|
| gru | 0.125 | 0.064 | 0.890 | 0.890 |
| mlp | 0.129 | 0.067 | 0.884 | 0.884 |

Thresholds are the highest validation scores achieving at least 0.80 recall; the remaining threshold metrics are measured on test.

## Paired ROC-AUC comparisons

Differences are first model minus second; p-values are two-sided paired bootstrap estimates.

| Comparison | Difference | 95% CI | p-value |
|---|---:|---:|---:|
| gru − gradient_boosting | -0.013 | [-0.026, -0.002] | 0.026 |
| gru − mlp | 0.006 | [-0.001, 0.012] | 0.074 |
| gradient_boosting − mlp | 0.019 | [0.006, 0.031] | 0.002 |

Models share a row-level split; absent patient identifiers prevent patient-level separation. Predictions and feature importance are not evidence of clinical utility.
