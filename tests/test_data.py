import numpy as np
import pytest

from deterioration.data import EXPECTED_COLUMNS, VITALS, load_data, vital_windows


def test_load_and_windows(sample_csv, sample_frame):
    frame = load_data(sample_csv)
    assert tuple(frame.columns) == EXPECTED_COLUMNS
    assert frame.shape == (200, 72)
    windows = vital_windows(frame)
    assert len(windows) == 200 * 7 * 5
    heart = windows.query("encounter == 0 and vital == 'freq_cardiaca'")
    assert heart.timepoint.tolist() == ["t0", "t1", "t2", "t3", "t4"]
    assert heart.value.iloc[0] == pytest.approx(sample_frame["document.freq_cardiaca(t)"].iloc[0])
    assert heart.time_delta.iloc[0] == pytest.approx(frame["delta_collect_timestamp_t-t1"].iloc[0])
    assert heart.vital_delta.iloc[0] == pytest.approx(
        frame["delta_document.freq_cardiaca_t-t1"].iloc[0]
    )
    assert heart[["time_delta", "vital_delta"]].iloc[-1].isna().all()
    assert set(windows.vital) == set(VITALS)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="make data"):
        load_data(tmp_path / "missing.csv")


@pytest.mark.parametrize("problem, message", [
    ("column", "missing"), ("extra", "extra"), ("type", "numeric"),
    ("null", "Missing values"), ("infinite", "non-finite"), ("target", "binary"),
])
def test_invalid_schema(sample_frame, tmp_path, problem, message):
    frame = sample_frame.copy()
    if problem == "column":
        frame = frame.drop(columns="age")
    elif problem == "extra":
        frame["patient_id"] = 1
    elif problem == "type":
        frame["age"] = "invalid"
    elif problem == "null":
        frame.loc[0, "age"] = np.nan
    elif problem == "infinite":
        frame.loc[0, "age"] = np.inf
    else:
        frame.loc[0, "outcome"] = 2
    path = tmp_path / "bad.csv"
    frame.to_csv(path, index=True)
    with pytest.raises(ValueError, match=message):
        load_data(path)
