from deterioration.features import feature_sets
from deterioration.tuning import search, seed_runs


def test_search_and_seed_refits(sample_frame):
    x, _ = feature_sets(sample_frame)
    train, val, test = x.iloc[:120], x.iloc[120:160], x.iloc[160:]
    y = sample_frame.outcome
    params, score = search("logistic_regression", train, y.iloc[:120], val, y.iloc[120:160],
                           trials=2)
    models, metrics = seed_runs("logistic_regression", params, train, y.iloc[:120],
                                val, y.iloc[120:160], test, y.iloc[160:], seeds=(0, 1))
    assert 0 <= score <= 1
    assert len(models) == 2 and metrics.shape == (2, 2)
