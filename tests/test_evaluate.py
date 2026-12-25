import pytest

from deterioration.evaluate import (
    calibration,
    paired_auc_bootstrap,
    ranking_metrics,
    select_threshold,
    threshold_metrics,
)


def test_perfect_scores_and_paired_comparison():
    y = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    result = ranking_metrics(y, scores)
    assert result["roc_auc"] == result["pr_auc"] == 1
    assert result["roc_auc_ci"] == (1, 1)
    assert result["pr_auc_ci"] == (1, 1)
    comparison = paired_auc_bootstrap(y, scores, scores)
    assert comparison["difference"] == 0
    assert comparison["ci"] == (0, 0)
    assert comparison["p_value"] == 1
    assert calibration(y, scores)["brier"] == pytest.approx(0.025)


def test_threshold_and_ci_ordering():
    y = [0, 1, 1, 1, 1, 1]
    scores = [0.6, 0.9, 0.8, 0.7, 0.7, 0.1]
    threshold = select_threshold(y, scores)
    assert threshold == 0.7
    assert threshold_metrics(y, scores, threshold) == {
        "recall": 0.8, "precision": 1.0, "specificity": 1.0, "f1": pytest.approx(8 / 9)
    }
    result = ranking_metrics(y, scores)
    for name in ("roc_auc_ci", "pr_auc_ci"):
        assert 0 <= result[name][0] <= result[name][1] <= 1
