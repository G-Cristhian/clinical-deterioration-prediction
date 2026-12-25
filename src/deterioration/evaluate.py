"""Ranking, calibration, threshold and paired bootstrap evaluation."""

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _inputs(y, scores):
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if (y.ndim != 1 or scores.shape != y.shape or len(y) == 0
            or not np.isin(y, [0, 1]).all() or np.unique(y).size != 2
            or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any()):
        raise ValueError("Expected binary labels with both classes and finite probabilities")
    return y, scores


def _bootstrap_indices(y, n_resamples, seed):
    if n_resamples < 1000:
        raise ValueError("At least 1000 bootstrap resamples are required")
    rng = np.random.default_rng(seed)
    count = 0
    while count < n_resamples:
        indices = rng.integers(0, len(y), len(y))
        if np.unique(y[indices]).size == 2:
            yield indices
            count += 1


def ranking_metrics(y, scores, n_resamples=1000, seed=42):
    """Return ROC-AUC and average precision with percentile bootstrap CIs.

    Resamples containing only one class are discarded. PR-AUC here is average
    precision, using the non-interpolated precision-recall step function.
    """
    y, scores = _inputs(y, scores)
    samples = np.array([
        (roc_auc_score(y[i], scores[i]), average_precision_score(y[i], scores[i]))
        for i in _bootstrap_indices(y, n_resamples, seed)
    ])
    intervals = np.percentile(samples, [2.5, 97.5], axis=0)
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "roc_auc_ci": tuple(intervals[:, 0]),
        "pr_auc": float(average_precision_score(y, scores)),
        "pr_auc_ci": tuple(intervals[:, 1]),
    }


def paired_auc_bootstrap(y, scores_a, scores_b, n_resamples=1000, seed=42):
    """Compare ROC-AUCs on the same rows; return difference, CI and two-sided p.

    The p-value is twice the smaller bootstrap fraction on either side of zero,
    capped at one. A zero difference counts on both sides.
    """
    y, a = _inputs(y, scores_a)
    _, b = _inputs(y, scores_b)
    differences = np.array([
        roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i])
        for i in _bootstrap_indices(y, n_resamples, seed)
    ])
    return {
        "difference": float(roc_auc_score(y, a) - roc_auc_score(y, b)),
        "ci": tuple(np.percentile(differences, [2.5, 97.5])),
        "p_value": float(min(1.0, 2 * min(np.mean(differences <= 0),
                                          np.mean(differences >= 0)))),
    }


def calibration(y, scores, n_bins=10):
    """Return nonempty uniform-bin reliability points and Brier score."""
    y, scores = _inputs(y, scores)
    observed, predicted = calibration_curve(y, scores, n_bins=n_bins, strategy="uniform")
    return {"mean_predicted": predicted, "fraction_positive": observed,
            "brier": float(brier_score_loss(y, scores))}


def select_threshold(y, scores, min_recall=0.8):
    """Select the highest observed validation score attaining the target recall."""
    y, scores = _inputs(y, scores)
    if not 0 < min_recall <= 1:
        raise ValueError("min_recall must be in (0, 1]")
    positives = np.sort(scores[y == 1])[::-1]
    return float(positives[int(np.ceil(min_recall * len(positives))) - 1])


def threshold_metrics(y, scores, threshold):
    """Score a threshold chosen independently of these rows."""
    y, scores = _inputs(y, scores)
    predictions = scores >= threshold
    tn, fp, _, _ = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
    }
