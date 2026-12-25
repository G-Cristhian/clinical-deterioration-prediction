import numpy as np
import pytest

from deterioration.features import feature_sets
from deterioration.models.baselines import baseline_models


@pytest.mark.parametrize("name", list(baseline_models()))
def test_baseline_fit_and_predict(sample_frame, name):
    x, _ = feature_sets(sample_frame)
    model = baseline_models()[name]
    model.fit(x.iloc[:150], sample_frame.outcome.iloc[:150])
    probabilities = model.predict_proba(x.iloc[150:])
    assert probabilities.shape == (50, 2)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1)
