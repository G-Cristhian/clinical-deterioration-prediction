"""Reproducible scikit-learn baseline estimators."""

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def baseline_models(seed: int = 42) -> dict:
    """Build fresh estimators with fit and predict_proba methods.

    Scaling for logistic regression and KNN is fitted within each training
    pipeline. Histogram gradient boosting operates directly on the inputs.
    """
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)
        ),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=seed),
    }
