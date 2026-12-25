"""Validation-only hyperparameter search and independent seeded refits."""

import inspect

import numpy as np
import optuna
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

NAMES = ("logistic_regression", "gradient_boosting", "mlp", "gru")


def build_model(name, params, seed, epochs=35):
    """Construct an estimator from a selected parameter dictionary."""
    if name == "logistic_regression":
        params = params.copy()
        if "alpha" in inspect.signature(LogisticRegression).parameters and "C" in params:
            params["alpha"] = 1 / params.pop("C")
        return make_pipeline(StandardScaler(), LogisticRegression(
            **params, random_state=seed, max_iter=2000))
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(**params, random_state=seed, max_iter=120)
    if name in ("mlp", "gru"):
        from deterioration.models.neural import NeuralClassifier
        return NeuralClassifier(sequence=name == "gru", seed=seed, epochs=epochs, **params)
    raise ValueError(f"Unknown model: {name}")


def fit_model(model, name, train, y_train, val, y_val):
    if name in ("mlp", "gru"):
        model.fit(train, y_train, val, y_val)
    else:
        model.fit(train, y_train)
    return model


def search(name, train, y_train, val, y_val, trials=20, seed=42, epochs=35):
    """Choose hyperparameters using validation ROC-AUC; test data is not accepted."""
    def objective(trial):
        if name == "logistic_regression":
            params = {"C": trial.suggest_float("C", 0.001, 100, log=True),
                      "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}
        elif name == "gradient_boosting":
            params = {"learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
                      "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 7, 31),
                      "l2_regularization": trial.suggest_float("l2_regularization", 0.001, 10, log=True)}
        else:
            params = {"hidden": trial.suggest_categorical("hidden", [32, 64, 96]),
                      "dropout": trial.suggest_float("dropout", 0.0, 0.4),
                      "lr": trial.suggest_float("lr", 0.0003, 0.003, log=True)}
        model = build_model(name, params, seed, epochs)
        fit_model(model, name, train, y_train, val, y_val)
        return roc_auc_score(y_val, model.predict_proba(val)[:, 1])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    with threadpool_limits(limits=1):
        study.optimize(objective, n_trials=trials, show_progress_bar=False)
    return study.best_params, study.best_value


def seed_runs(name, params, train, y_train, val, y_val, test, y_test,
              seeds=(0, 1, 2, 3, 4), epochs=35):
    """Refit selected parameters, returning models and test ranking metrics by seed."""
    rows, models = [], []
    with threadpool_limits(limits=1):
        for seed in seeds:
            model = build_model(name, params, seed, epochs)
            fit_model(model, name, train, y_train, val, y_val)
            scores = model.predict_proba(test)[:, 1]
            rows.append((roc_auc_score(y_test, scores), average_precision_score(y_test, scores)))
            models.append(model)
    return models, np.asarray(rows)
