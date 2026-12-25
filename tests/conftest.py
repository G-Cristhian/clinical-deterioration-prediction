import numpy as np
import pandas as pd
import pytest

from deterioration.data import EXPECTED_COLUMNS


@pytest.fixture
def sample_frame():
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(size=(200, len(EXPECTED_COLUMNS))), columns=EXPECTED_COLUMNS)
    frame["outcome"] = np.tile([0, 0, 0, 1], 50)
    return frame


@pytest.fixture
def sample_csv(sample_frame, tmp_path):
    path = tmp_path / "records.csv"
    sample_frame.to_csv(path, index=True)
    return path
