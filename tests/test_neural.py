import numpy as np
import pytest

pytest.importorskip("torch")

from deterioration.features import feature_sets
from deterioration.models.neural import NeuralClassifier


@pytest.mark.parametrize("sequence", [False, True])
def test_neural_probabilities_are_deterministic(sample_frame, sequence):
    x, _ = feature_sets(sample_frame)
    y = sample_frame.outcome
    predictions = []
    for _ in range(2):
        model = NeuralClassifier(sequence=sequence, epochs=3, hidden=8, seed=5)
        model.fit(x.iloc[:150], y.iloc[:150], x.iloc[150:], y.iloc[150:])
        predictions.append(model.predict_proba(x.iloc[150:]))
    assert predictions[0].shape == (50, 2)
    np.testing.assert_allclose(predictions[0].sum(axis=1), 1)
    np.testing.assert_array_equal(*predictions)
