"""Load and validate the publisher's five-observation vital-sign windows."""

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

VITALS = (
    "freq_cardiaca", "freq_respiratoria", "glicemia_capilar", "pa_diastolica",
    "pa_sistolica", "sat_o2", "temperatura",
)
GAPS = ("t-t1", "t1-t2", "t2-t3", "t3-t4")
BASE_COLUMNS = ("days_from_entrance", "age", "document.sexo", "UTI")
TIME_COLUMNS = tuple(f"delta_collect_timestamp_{gap}" for gap in GAPS)
VITAL_COLUMNS = tuple(
    f"document.{vital}({'t' if i == 0 else f't-{i}'})"
    for vital in VITALS for i in range(5)
)
DELTA_COLUMNS = tuple(f"delta_document.{vital}_{gap}" for vital in VITALS for gap in GAPS)
EXPECTED_COLUMNS = (*BASE_COLUMNS, *TIME_COLUMNS, *VITAL_COLUMNS, *DELTA_COLUMNS, "outcome")


def load_data(path: str | Path = "data/raw/heg_sample_data.csv") -> pd.DataFrame:
    """Read the CSV, discard its export index, and validate its numeric schema."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found at {path}; run make data or place the CSV there.")
    frame = pd.read_csv(path)
    if "Unnamed: 0" in frame.columns:
        frame = frame.drop(columns="Unnamed: 0")
    missing = sorted(set(EXPECTED_COLUMNS) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(EXPECTED_COLUMNS))
    if missing or extra:
        raise ValueError(f"Unexpected columns: missing={missing}, extra={extra}")
    if frame.empty:
        raise ValueError("Dataset contains no rows")
    bad_types = [name for name in EXPECTED_COLUMNS if not is_numeric_dtype(frame[name])]
    if bad_types:
        raise ValueError(f"Columns must be numeric: {bad_types}")
    if frame.isna().any().any():
        raise ValueError(f"Missing values in columns: {frame.columns[frame.isna().any()].tolist()}")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Dataset contains non-finite values")
    if not frame["outcome"].isin([0, 1]).all():
        raise ValueError("outcome must be binary (0 or 1)")
    return frame.loc[:, list(EXPECTED_COLUMNS)]


def vital_windows(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row per encounter, vital and timepoint, ordered t0 through t4.

    The CSV names readings ``document.<vital>(t)`` and ``(t-1)`` through
    ``(t-4)``; t0 is the most recent. Columns ``delta_collect_timestamp_t-t1``
    through ``t3-t4`` describe adjacent gaps, and ``delta_document.<vital>_*``
    names the corresponding vital differences. Both deltas are attached to the
    newer point of each pair; t4 has no following delta and is missing there.
    All values, including time gaps, are publisher-standardised.
    """
    parts = []
    for vital in VITALS:
        for i in range(5):
            suffix = "t" if i == 0 else f"t-{i}"
            part = pd.DataFrame({
                "encounter": np.arange(len(frame)), "vital": vital, "timepoint": f"t{i}",
                "value": frame[f"document.{vital}({suffix})"].to_numpy(),
                "time_delta": frame[TIME_COLUMNS[i]].to_numpy() if i < 4 else np.nan,
                "vital_delta": (
                    frame[f"delta_document.{vital}_{GAPS[i]}"].to_numpy() if i < 4 else np.nan
                ),
            })
            parts.append(part)
    return pd.concat(parts, ignore_index=True).sort_values(
        ["encounter", "vital", "timepoint"], ignore_index=True
    )
