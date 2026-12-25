"""Run baseline comparisons with training-only fitting and validation thresholds."""

import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from deterioration.data import load_data
from deterioration.evaluate import calibration, ranking_metrics, select_threshold, threshold_metrics
from deterioration.features import feature_sets
from deterioration.models.baselines import baseline_models
from deterioration.split import split_data


def run_baselines(frame: pd.DataFrame, output: str | Path = "reports/baselines.csv",
                  seed: int = 42, n_resamples: int = 1000) -> pd.DataFrame:
    """Fit six models and save validation and test metrics, one row per model.

    Each model's validation recall threshold is applied unchanged to test. The
    reliability arrays in the CSV are JSON lists of nonempty uniform-bin points.
    """
    parts = split_data(frame, seed=seed)
    features = [feature_sets(part) for part in parts]
    rows = []
    # Limiting numerical-library threads avoids oversubscription for small models.
    with threadpool_limits(limits=1):
        for feature_index, feature_name in enumerate(("base", "engineered")):
            train, val, test = (pair[feature_index] for pair in features)
            for name, model in baseline_models(seed).items():
                model.fit(train, parts[0]["outcome"])
                val_scores = model.predict_proba(val)[:, 1]
                test_scores = model.predict_proba(test)[:, 1]
                threshold = select_threshold(parts[1]["outcome"], val_scores)
                row = {"model": name, "feature_set": feature_name, "threshold": threshold}
                for label, labels, scores in (("val", parts[1]["outcome"], val_scores),
                                               ("test", parts[2]["outcome"], test_scores)):
                    ranking = ranking_metrics(labels, scores, n_resamples, seed)
                    for metric in ("roc_auc", "pr_auc"):
                        row[f"{label}_{metric}"] = ranking[metric]
                        row[f"{label}_{metric}_ci_low"], row[f"{label}_{metric}_ci_high"] = (
                            ranking[f"{metric}_ci"]
                        )
                    curve = calibration(labels, scores)
                    row[f"{label}_brier"] = curve["brier"]
                    for key in ("mean_predicted", "fraction_positive"):
                        row[f"{label}_calibration_{key}"] = json.dumps(curve[key].tolist())
                    for metric, value in threshold_metrics(labels, scores, threshold).items():
                        row[f"{label}_{metric}"] = value
                rows.append(row)
    result = pd.DataFrame(rows)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    return result


def run_from_file(path: str | Path = "data/raw/heg_sample_data.csv") -> pd.DataFrame:
    """Load the development dataset and run the baseline experiment."""
    return run_baselines(load_data(path))
