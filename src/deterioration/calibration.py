"""Validation-fitted sigmoid calibration for neural probabilities."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


class SigmoidCalibrator:
    """Fit a monotone sigmoid to a trained model's validation predictions."""

    def __init__(self, model, val, labels):
        self.model = model
        x = logit(np.clip(model.predict_proba(val)[:, 1], 1e-7, 1 - 1e-7))
        y = np.asarray(labels)

        def loss(params):
            z = params[0] * x + params[1]
            return np.mean(np.logaddexp(0, z) - y * z)

        result = minimize(loss, [1.0, 0.0], method="L-BFGS-B",
                          bounds=[(1e-8, None), (None, None)],
                          options={"ftol": 1e-12, "gtol": 1e-9})
        if not result.success:
            raise RuntimeError(f"Sigmoid calibration failed: {result.message}")
        self.slope, self.intercept = result.x

    def predict_proba(self, features):
        scores = self.model.predict_proba(features)[:, 1]
        logits = logit(np.clip(scores, 1e-7, 1 - 1e-7))
        calibrated = expit(self.slope * logits + self.intercept)
        return np.column_stack((1 - calibrated, calibrated))
