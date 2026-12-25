"""Run the baseline experiment on the local dataset."""

from deterioration.experiments import run_from_file

if __name__ == "__main__":
    results = run_from_file()
    print(results[["model", "feature_set", "test_roc_auc", "test_pr_auc", "test_brier"]]
          .to_string(index=False))
    print("Saved reports/baselines.csv")
