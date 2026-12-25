# Logistic regression baseline comparison

The earlier project reported test ROC-AUC 0.9078 for balanced logistic regression.
Its split first held out 15% as test, then split the remainder into train and
validation. The current split first holds out 30%, then divides that holdout.
Both use seed 42, but they produce different test rows. The earlier run also
retained exact duplicates and used 21 window summary features. The present
baseline removes duplicate predictor rows before splitting.

A retrospective diagnostic on the development CSV compared validation-selected
C values from {0.01, 0.1, 1, 10}, using training-fitted scaling and lbfgs with
2,000 iterations. These test-set comparisons explain a historical discrepancy;
they were not used to select the final pipeline or its hyperparameters.

| Split and predictors | Weight | Selected C | Validation ROC-AUC | Test ROC-AUC |
|---|---|---:|---:|---:|
| Current, deduplicated, raw | none | 1 | 0.8953 | 0.8703 |
| Current, deduplicated, raw | balanced | 1 | 0.8963 | 0.8697 |
| Current, deduplicated, current engineered | balanced | 0.1 | 0.9004 | 0.8845 |
| Earlier split, duplicates retained, raw | balanced | 10 | 0.8952 | 0.9026 |
| Earlier split, duplicates retained, earlier summaries | balanced | 1 | 0.8971 | 0.9078 |
| Earlier split, deduplicated, raw | balanced | 1 | 0.8710 | 0.8996 |
| Current split, duplicates retained, raw | balanced | 1 | 0.8767 | 0.8868 |

The earlier result is reproducible with its split and features. The changed split
construction and duplicate removal both alter which rows appear in each
partition; only two of 13,652 rows are exact predictor duplicates, but removing
them before random splitting changes the random assignment of many rows. On the
current split, balancing and tuning C alone did not close the gap, while adding
current engineered features improved the score. The diagnostic fits converged in
at most 115 iterations, well below the limit, with no convergence warnings.
These observations do not isolate an inherent benefit of retaining duplicates,
and test-set sampling variation and the absence of patient identifiers limit
comparisons across splits.
