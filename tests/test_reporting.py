import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from deterioration.reporting import _tree_shap_plot


def test_tree_importance_plot(sample_frame, tmp_path):
    features = sample_frame.drop(columns="outcome").iloc[:, :8]
    model = HistGradientBoostingClassifier(max_iter=3).fit(features, sample_frame.outcome)
    path = tmp_path / "importance.png"
    _tree_shap_plot(model, features.iloc[:20], path)
    assert path.is_file() and np.isfinite(path.stat().st_size) and path.stat().st_size > 0
