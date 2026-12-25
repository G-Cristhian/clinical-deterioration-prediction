import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from deterioration.calibration import SigmoidCalibrator


def test_sigmoid_fits_validation_and_preserves_ranking():
    class Model:
        def predict_proba(self, features):
            p = np.asarray(features)
            return np.column_stack((1 - p, p))

    scores = np.linspace(0.1, 0.9, 100)
    labels = np.array([0] * 70 + [1] * 30)
    calibrated = SigmoidCalibrator(Model(), scores, labels).predict_proba(scores)[:, 1]
    assert brier_score_loss(labels, calibrated) < brier_score_loss(labels, scores)
    assert roc_auc_score(labels, calibrated) == roc_auc_score(labels, scores)
