import numpy as np
import pytest

from deterioration.data import VITALS
from deterioration.features import feature_sets


def test_window_features(sample_frame):
    for vital in VITALS:
        for i in range(5):
            suffix = "t" if i == 0 else f"t-{i}"
            sample_frame[f"document.{vital}({suffix})"] = 8 - 2 * i
    sample_frame["document.pa_sistolica(t)"] = 0
    base, augmented = feature_sets(sample_frame)
    assert "outcome" not in base
    assert augmented["freq_cardiaca_slope"].iloc[0] == pytest.approx(2)
    assert augmented["freq_cardiaca_delta"].iloc[0] == pytest.approx(2)
    assert augmented["freq_cardiaca_range"].iloc[0] == pytest.approx(8)
    assert augmented["shock_index_proxy"].iloc[0] == pytest.approx(8)
    assert np.isfinite(augmented.to_numpy()).all()
