"""Features derived from publisher-standardised five-point windows.

The source gaps are standardised, so slopes use equally spaced observations,
ordered oldest to newest. Shock index is a finite proxy, HR / (1 + |SBP|),
not the clinical HR/SBP ratio: neither vital is available in clinical units.
"""

import numpy as np
import pandas as pd

from deterioration.data import VITALS, vital_windows


def feature_sets(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return raw predictors and those predictors augmented with window features."""
    base = frame.drop(columns="outcome", errors="ignore").copy()
    windows = vital_windows(frame)
    values = {}
    for vital in VITALS:
        values[vital] = windows.loc[windows.vital == vital, "value"].to_numpy().reshape(-1, 5)
    engineered = {}
    # Input order is newest to oldest; reverse to measure change toward the present.
    x = np.arange(5, dtype=float) - 2
    for vital, window in values.items():
        engineered[f"{vital}_slope"] = window[:, ::-1] @ x / (x @ x)
        engineered[f"{vital}_delta"] = window[:, 0] - window[:, 1]
        engineered[f"{vital}_min"] = window.min(axis=1)
        engineered[f"{vital}_max"] = window.max(axis=1)
        engineered[f"{vital}_range"] = np.ptp(window, axis=1)
    heart, systolic = values["freq_cardiaca"], values["pa_sistolica"]
    shock = heart / (1 + np.abs(systolic))
    engineered["shock_index_proxy"] = shock[:, 0]
    engineered["shock_index_proxy_slope"] = shock[:, ::-1] @ x / (x @ x)
    engineered["pulse_pressure_proxy"] = systolic[:, 0] - values["pa_diastolica"][:, 0]
    engineered["respiratory_oxygen_interaction"] = (
        values["freq_respiratoria"][:, 0] * values["sat_o2"][:, 0]
    )
    engineered["heart_respiratory_interaction"] = heart[:, 0] * values["freq_respiratoria"][:, 0]
    additions = pd.DataFrame(engineered, index=frame.index)
    return base, pd.concat([base, additions], axis=1)
