import json

import pandas as pd

from deterioration.experiments import run_baselines


def test_runner_uses_validation_threshold_and_writes_metrics(sample_frame, tmp_path, monkeypatch):
    # Bootstrap is tested separately; avoid repeating it twelve times here.
    def ranking(y, scores, n_resamples, seed):
        return {"roc_auc": 0.5, "roc_auc_ci": (0.4, 0.6),
                "pr_auc": 0.3, "pr_auc_ci": (0.2, 0.4)}

    monkeypatch.setattr("deterioration.experiments.ranking_metrics", ranking)
    path = tmp_path / "baselines.csv"
    result = run_baselines(sample_frame, path)
    assert len(result) == 6
    assert set(result.feature_set) == {"base", "engineered"}
    assert (result.val_recall >= 0.8).all()
    assert len(pd.read_csv(path)) == 6
    assert json.loads(result.test_calibration_mean_predicted.iloc[0])
