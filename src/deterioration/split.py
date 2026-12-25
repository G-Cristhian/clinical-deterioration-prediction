"""Stratified splitting and simple leakage diagnostics."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def split_data(frame: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, ...]:
    """Split independent rows into stratified 70%, 15%, and 15% partitions."""
    predictors = frame.columns.drop("outcome").tolist()
    if frame.groupby(predictors, dropna=False)["outcome"].nunique().gt(1).any():
        raise ValueError("Identical predictors have conflicting outcomes")
    frame = frame.drop_duplicates(subset=predictors)
    train, holdout = train_test_split(
        frame, test_size=0.30, random_state=seed, stratify=frame["outcome"]
    )
    val, test = train_test_split(
        holdout, test_size=0.50, random_state=seed, stratify=holdout["outcome"]
    )
    return train.copy(), val.copy(), test.copy()


def duplicate_overlap(parts: tuple[pd.DataFrame, ...]) -> dict[str, int]:
    """Count distinct predictor rows shared by each pair of partitions."""
    names = ("train", "val", "test")
    if len(parts) != 3:
        raise ValueError("Expected train, validation, and test partitions")
    result = {}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        left = parts[i].drop(columns="outcome").drop_duplicates()
        right = parts[j].drop(columns="outcome").drop_duplicates()
        result[f"{names[i]}-{names[j]}"] = len(left.merge(right, how="inner"))
    return result


def near_perfect_features(frame: pd.DataFrame, threshold: float = 0.99) -> dict[str, float]:
    """Flag features predicting outcome by a single cutoff in either direction.

    Accuracy is measured on the supplied data; this diagnostic does not rule
    out nonlinear, multivariate or temporal leakage.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    target = frame["outcome"].to_numpy()
    scores = {}
    for name in frame.columns.drop("outcome"):
        values = frame[name].to_numpy()
        order = np.argsort(values, kind="stable")
        ordered = target[order]
        cumulative = np.r_[0, np.cumsum(ordered)]
        cuts = np.r_[0, np.flatnonzero(values[order][:-1] != values[order][1:]) + 1, len(values)]
        correct = cuts - cumulative[cuts] + cumulative[-1] - cumulative[cuts]
        best = max(correct.max(), (len(values) - correct).max()) / len(values)
        if best >= threshold:
            scores[name] = float(best)
    return scores
