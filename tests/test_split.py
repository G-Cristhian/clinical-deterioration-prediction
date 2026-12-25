import pandas as pd
import pytest

from deterioration.split import duplicate_overlap, near_perfect_features, split_data


def test_stratified_split_and_determinism(sample_frame):
    parts = split_data(sample_frame)
    assert [len(p) for p in parts] == [140, 30, 30]
    assert all(abs(p.outcome.mean() - sample_frame.outcome.mean()) < 0.02 for p in parts)
    assert all(value == 0 for value in duplicate_overlap(parts).values())
    assert all(a.index.equals(b.index) for a, b in zip(parts, split_data(sample_frame)))
    assert not (set(parts[0].index) & set(parts[1].index))
    assert not (set(parts[0].index) & set(parts[2].index))
    assert not (set(parts[1].index) & set(parts[2].index))


def test_duplicate_rows_and_conflicting_labels(sample_frame):
    repeated = pd.concat([sample_frame, sample_frame.iloc[[0]]], ignore_index=True)
    assert sum(map(len, split_data(repeated))) == len(sample_frame)
    assert not any(duplicate_overlap(split_data(repeated)).values())
    repeated.loc[len(repeated) - 1, "outcome"] = 1 - repeated.loc[0, "outcome"]
    with pytest.raises(ValueError, match="conflicting"):
        split_data(repeated)


def test_feature_screen():
    frame = pd.DataFrame({"outcome": [0, 0, 1, 1], "leak": [2, 3, 8, 9], "noise": [0, 1, 0, 1]})
    assert near_perfect_features(frame) == {"leak": 1.0}
