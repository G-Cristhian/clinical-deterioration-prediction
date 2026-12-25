"""Final held-out evaluation, comparisons, and compact figures."""

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from deterioration.evaluate import (
    calibration,
    paired_auc_bootstrap,
    ranking_metrics,
    select_threshold,
    threshold_metrics,
)


def evaluate_models(models, seed_metrics, validation_auc, val, y_val, test, y_test, output):
    """Evaluate seed-zero refits and write tables and figures to output."""
    output = Path(output)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    order = sorted(models, key=validation_auc.get, reverse=True)
    predictions, rows = {}, []
    for name in order:
        model = models[name]
        scores = model.predict_proba(test)[:, 1]
        predictions[name] = scores
        ranking = ranking_metrics(y_test, scores)
        threshold = select_threshold(y_val, model.predict_proba(val)[:, 1])
        curve = calibration(y_test, scores)
        runs = seed_metrics[name]
        row = {"model": name, "validation_roc_auc": validation_auc[name],
               "roc_auc": ranking["roc_auc"], "roc_auc_low": ranking["roc_auc_ci"][0],
               "roc_auc_high": ranking["roc_auc_ci"][1], "pr_auc": ranking["pr_auc"],
               "pr_auc_low": ranking["pr_auc_ci"][0], "pr_auc_high": ranking["pr_auc_ci"][1],
               "brier": curve["brier"], "seed_roc_mean": runs[:, 0].mean(),
               "seed_roc_std": runs[:, 0].std(), "seed_pr_mean": runs[:, 1].mean(),
               "seed_pr_std": runs[:, 1].std(), "threshold": threshold}
        if name in ("mlp", "gru"):
            raw_scores = model.model.predict_proba(test)[:, 1]
            row["uncalibrated_brier"] = calibration(y_test, raw_scores)["brier"]
            row["uncalibrated_roc_auc"] = roc_auc_score(y_test, raw_scores)
        row.update(threshold_metrics(y_test, scores, threshold))
        rows.append(row)
    comparisons = []
    for a, b in combinations(order[:3], 2):
        result = paired_auc_bootstrap(y_test, predictions[a], predictions[b])
        comparisons.append((a, b, result))
    table = pd.DataFrame(rows)
    for a, b, result in comparisons:
        table[f"paired_{a}_vs_{b}_difference"] = np.where(table.model == a, result["difference"], np.nan)
        table[f"paired_{a}_vs_{b}_low"] = np.where(table.model == a, result["ci"][0], np.nan)
        table[f"paired_{a}_vs_{b}_high"] = np.where(table.model == a, result["ci"][1], np.nan)
        table[f"paired_{a}_vs_{b}_p"] = np.where(table.model == a, result["p_value"], np.nan)
    table.to_csv(output / "results.csv", index=False)
    lines = ["# Model results", "", ("Models are ordered by validation ROC-AUC; final metrics use seed 0. "
             "Intervals are 95% percentile bootstrap intervals (1,000 resamples). "
             "PR-AUC is average precision. Seed variability uses population standard deviation."), "",
             ("| Model | Validation ROC-AUC | Test ROC-AUC (95% CI) | Test PR-AUC (95% CI) | "
             "Brier | Seed ROC-AUC mean ± SD | Seed PR-AUC mean ± SD | Threshold | "
             "Recall | Precision | Specificity | F1 |"),
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['validation_roc_auc']:.3f} | "
                     f"{r['roc_auc']:.3f} ({r['roc_auc_low']:.3f}–{r['roc_auc_high']:.3f}) | "
                     f"{r['pr_auc']:.3f} ({r['pr_auc_low']:.3f}–{r['pr_auc_high']:.3f}) | "
                     f"{r['brier']:.3f} | {r['seed_roc_mean']:.3f} ± {r['seed_roc_std']:.3f} | "
                     f"{r['seed_pr_mean']:.3f} ± {r['seed_pr_std']:.3f} | {r['threshold']:.3f} | "
                     f"{r['recall']:.3f} | {r['precision']:.3f} | {r['specificity']:.3f} | "
                     f"{r['f1']:.3f} |")
    lines += ["", ("Neural probabilities use a sigmoid fitted on validation predictions. "
              "The constrained positive slope preserves ranking; the uncalibrated and calibrated "
              "test scores are shown below."), "",
              "| Model | Brier before | Brier after | ROC-AUC before | ROC-AUC after |",
              "|---|---:|---:|---:|---:|"]
    for r in rows:
        if "uncalibrated_brier" in r:
            lines.append(f"| {r['model']} | {r['uncalibrated_brier']:.3f} | {r['brier']:.3f} | "
                         f"{r['uncalibrated_roc_auc']:.3f} | {r['roc_auc']:.3f} |")
    lines += ["", ("Thresholds are the highest validation scores achieving at least 0.80 recall; "
              "the remaining threshold metrics are measured on test."), "", "## Paired ROC-AUC comparisons", "",
              "Differences are first model minus second; p-values are two-sided paired bootstrap estimates.", "",
              "| Comparison | Difference | 95% CI | p-value |", "|---|---:|---:|---:|"]
    for a, b, result in comparisons:
        low, high = result["ci"]
        lines.append(f"| {a} − {b} | {result['difference']:.3f} | "
                     f"[{low:.3f}, {high:.3f}] | {result['p_value']:.3f} |")
    lines += ["", ("Models share a row-level split; absent patient identifiers prevent patient-level "
              "separation. Predictions and feature importance are not evidence of clinical utility.")]
    (output / "results.md").write_text("\n".join(lines) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for name in order[:3]:
        fpr, tpr, _ = roc_curve(y_test, predictions[name])
        precision, recall, _ = precision_recall_curve(y_test, predictions[name])
        axes[0].plot(fpr, tpr, label=name)
        axes[1].plot(recall, precision, label=name)
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set(xlabel="False positive rate", ylabel="Recall", title="ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "roc_pr.png", dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], "--", color="grey")
    for name in order[:3]:
        curve = calibration(y_test, predictions[name])
        ax.plot(curve["mean_predicted"], curve["fraction_positive"], marker="o", label=name)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed fraction", title="Calibration")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "calibration.png", dpi=120)
    plt.close(fig)
    if order[0] == "gradient_boosting":
        _tree_shap_plot(models[order[0]], test, figures / "shap_top15.png")
    else:
        _permutation_plot(models[order[0]], test, y_test, figures / "shap_top15.png")
    return table


def _permutation_plot(model, test, labels, path):
    """Plot test-set permutation importance for the validation-selected model."""
    rng = np.random.default_rng(42)
    base = roc_auc_score(labels, model.predict_proba(test)[:, 1])
    values = []
    for column in test.columns:
        altered = test.copy()
        altered[column] = rng.permutation(altered[column].to_numpy())
        values.append(base - roc_auc_score(labels, model.predict_proba(altered)[:, 1]))
    top = np.argsort(values)[-15:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(np.array(test.columns)[top], np.array(values)[top])
    ax.set(xlabel="Decrease in test ROC-AUC", title="Permutation importance (one shuffle)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _tree_shap_plot(model, test, path):
    """Plot mean absolute TreeExplainer values for the selected tree model."""
    import shap

    values = np.asarray(shap.TreeExplainer(model).shap_values(test))
    importance = np.abs(values).mean(axis=0)
    top = np.argsort(importance)[-15:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(np.array(test.columns)[top], importance[top])
    ax.set(xlabel="Mean absolute SHAP value (log-odds)", title="Tree feature importance")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
