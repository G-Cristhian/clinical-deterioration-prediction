"""Run baseline, tuning, seeded refits, and held-out reporting."""

import argparse
import json
from pathlib import Path

import optuna
from threadpoolctl import threadpool_limits

from deterioration.calibration import SigmoidCalibrator
from deterioration.data import load_data
from deterioration.experiments import run_baselines
from deterioration.features import feature_sets
from deterioration.reporting import evaluate_models
from deterioration.split import split_data
from deterioration.tuning import NAMES, search, seed_runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Use tiny search and training budgets")
    args = parser.parse_args()
    trials, epochs = (2, 3) if args.fast else (20, 35)
    output = Path("reports")
    output.mkdir(exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    frame = load_data()
    print("Running baselines and feature ablation", flush=True)
    run_baselines(frame, output / "baselines.csv")
    parts = split_data(frame)
    train, val, test = (feature_sets(part)[1] for part in parts)
    y_train, y_val, y_test = (part.outcome for part in parts)
    models, metrics, validation, selected = {}, {}, {}, {}
    with threadpool_limits(limits=1):
        for name in NAMES:
            print(f"Tuning {name} ({trials} trials)", flush=True)
            params, validation[name] = search(name, train, y_train, val, y_val,
                                               trials=trials, epochs=epochs)
            selected[name] = {"params": params, "validation_roc_auc": validation[name]}
            fitted, metrics[name] = seed_runs(name, params, train, y_train, val, y_val,
                                              test, y_test, epochs=epochs)
            models[name] = (SigmoidCalibrator(fitted[0], val, y_val)
                            if name in ("mlp", "gru") else fitted[0])
        (output / "tuning.json").write_text(json.dumps(selected, indent=2) + "\n")
        print("Evaluating and drawing figures", flush=True)
        evaluate_models(models, metrics, validation, val, y_val, test, y_test, output)
    print("Finished: reports/results.md", flush=True)


if __name__ == "__main__":
    main()
