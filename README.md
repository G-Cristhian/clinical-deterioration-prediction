# Clinical Deterioration Prediction

[![CI](https://github.com/G-Cristhian/clinical-deterioration-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/G-Cristhian/clinical-deterioration-prediction/actions/workflows/ci.yml)

This project predicts clinical deterioration from the last five readings of seven vital signs using a sample from a Brazilian cancer centre. On a held-out row-level test split, gradient boosting achieved ROC-AUC 0.903 and PR-AUC 0.678; the models were developed on 13,652 pre-standardised records with a binary outcome.

## Results

Models are ordered by validation ROC-AUC; final metrics use seed 0. Intervals are 95% percentile bootstrap intervals (1,000 resamples). PR-AUC is average precision. Seed variability uses population standard deviation over five runs.

| Model | Validation ROC-AUC | Test ROC-AUC (95% CI) | Test PR-AUC (95% CI) | Brier | Seed ROC-AUC mean ± SD | Seed PR-AUC mean ± SD | Threshold | Recall | Precision | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru | 0.910 | 0.890 (0.868–0.914) | 0.669 (0.609–0.727) | 0.064 | 0.891 ± 0.001 | 0.667 ± 0.002 | 0.117 | 0.818 | 0.396 | 0.824 | 0.534 |
| gradient_boosting | 0.909 | 0.903 (0.883–0.923) | 0.678 (0.619–0.735) | 0.064 | 0.903 ± 0.000 | 0.678 ± 0.000 | 0.086 | 0.822 | 0.388 | 0.817 | 0.527 |
| mlp | 0.906 | 0.884 (0.861–0.908) | 0.646 (0.586–0.706) | 0.067 | 0.887 ± 0.002 | 0.657 ± 0.008 | 0.120 | 0.806 | 0.383 | 0.817 | 0.519 |
| logistic_regression | 0.901 | 0.886 (0.861–0.911) | 0.650 (0.593–0.711) | 0.067 | 0.886 ± 0.000 | 0.650 ± 0.000 | 0.115 | 0.794 | 0.387 | 0.823 | 0.521 |

Thresholds are the highest validation scores achieving at least 0.80 recall; the remaining threshold metrics are measured on test.

Differences are first model minus second; p-values are two-sided paired bootstrap estimates.

| Comparison | Difference | 95% CI | p-value |
|---|---:|---:|---:|
| gru − gradient_boosting | -0.013 | [-0.026, -0.002] | 0.026 |
| gru − mlp | 0.006 | [-0.001, 0.012] | 0.074 |
| gradient_boosting − mlp | 0.019 | [0.006, 0.031] | 0.002 |

Gradient boosting has the highest test ROC-AUC and is significantly better than the GRU on this paired comparison (p = 0.026), although the GRU led on validation. The simple tree model wins here: this is a small tabular dataset with only five timepoints and pre-standardised values, and trees can capture interactions and trends on their own. In the baseline ablation, engineered features improved logistic regression test ROC-AUC from 0.870 to 0.886, while boosting moved from 0.902 to 0.900.

The GRU and MLP use a sigmoid fitted to validation predictions to correct probability calibration after class-weighted training. Its constrained positive slope preserves ranking; test Brier improved from 0.125 to 0.064 for the GRU and from 0.129 to 0.067 for the MLP, with ROC-AUC unchanged to three decimals. The same validation set also supports tuning and early stopping, so calibration performance needs independent confirmation.

The earlier project reported ROC-AUCs of 0.908 for logistic regression, 0.907 for the DNN, and 0.819 for KNN. Those figures are not directly comparable: the split construction, duplicate handling, and features changed, producing different test rows; see [the detailed comparison](docs/results-notes.md).

![ROC and precision-recall curves](reports/figures/roc_pr.png)

![Calibration curves](reports/figures/calibration.png)

## Clinical threshold

For each model, the threshold is chosen on validation to reach recall of at least 0.80, then applied unchanged to test. At the gradient boosting test operating point, recall is 0.822 and precision is 0.388: it catches about 82% of labelled deteriorations, and roughly one in 2.6 alerts is a true case. This is an evaluation of a dataset label, not a validated clinical alert.

## Run

Python 3.10 or newer and a CPU are sufficient. The full run takes about three minutes after setup on the development machine; time varies by hardware. PyTorch is installed from the CPU wheel index.

```bash
make setup && make data && make run
```

For a smaller search and training budget, use `make run-fast`. `make data` first tries an anonymous Kaggle download. If it fails, set `KAGGLE_USERNAME` and `KAGGLE_KEY` (or `KAGGLE_API_TOKEN`), or manually place `heg_sample_data.csv` in `data/raw/`. Reports are written to `reports/`; the fast run overwrites them.

## Project structure

```text
src/deterioration/  data validation, features, models, evaluation and reporting
scripts/            data download and experiment entry points
tests/              synthetic-data tests
docs/               data, feature and comparison notes
reports/            results and figures
```

## Limitations

- No patient IDs are available, so the split is row-level; windows from the same patient may appear in more than one partition.
- The sample comes from a single centre, and external generalisation is unknown.
- Values and time gaps were pre-standardised; clinical units and the real observation-window duration cannot be recovered. The outcome horizon is also undocumented.
- The engineered shock index is a proxy using standardised values, not the clinical ratio.
- This work has not been clinically validated and is not for patient care.

## Design decisions / what I learned

- Remove exact duplicate predictor rows before splitting, and check for conflicting labels and overlap.
- Fit scaling on training data and select hyperparameters, calibration, and operating thresholds using validation data.
- Compare raw and engineered features: useful additions to a linear model do not necessarily improve trees.
- Use paired bootstrap comparisons and confidence intervals to put small differences in context.
- Report precision alongside recall: a high-recall threshold still produces many false alerts.
- Measure calibration separately from ranking; class weighting can improve training while distorting probabilities.

## Data and credits

The dataset is [One of the biggest Brazilian cancers center](https://www.kaggle.com/datasets/jhonatankobylarz/one-of-the-biggest-brazilian-cancers-center), published on Kaggle by jhonatankobylarz. Its license is listed as Unknown, so the data is not redistributed here. The source paper is *Machine Learning Early Warning System: a Multicenter Validation in Brazilian Hospitals* (CBMS 2020).

## License

MIT. See [LICENSE](LICENSE).
