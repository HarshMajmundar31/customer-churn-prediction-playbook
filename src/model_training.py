"""Compare models on development folds and evaluate the frozen choice once."""

from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data_preprocessor import build_preprocessor
from src.training_contract import RANDOM_SEED


MIN_CUSTOMERS_PER_CLASS = 20
MIN_AP_GAIN = 0.05
RELIABILITY_BINS = 5


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=RANDOM_SEED, n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.05,
            eval_metric="logloss", random_state=RANDOM_SEED, n_jobs=1,
        ),
    }


def select_threshold(labels, probabilities):
    """Maximize F1 on out-of-fold scores; prefer fewer alerts on ties."""
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(precision), where=(precision + recall) > 0,
    )
    tied = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))
    index = tied[-1]
    return float(thresholds[index]), float(f1[index])


def reliability_table(labels, probabilities):
    scores = np.asarray(probabilities)
    bins = np.minimum((scores * RELIABILITY_BINS).astype(int), RELIABILITY_BINS - 1)
    return (
        pd.DataFrame({"Bin": bins, "Average score": scores, "Observed churn rate": np.asarray(labels)})
        .groupby("Bin", as_index=False)
        .agg({"Average score": "mean", "Observed churn rate": ["mean", "size"]})
        .set_axis(["Bin", "Average score", "Observed churn rate", "Records"], axis=1)
    )


def _customer_support(y, groups):
    if groups is None:
        return {str(label): 0 for label in (0, 1)}
    return {str(label): int(groups[y.eq(label)].nunique()) for label in (0, 1)}


def scoring_eligibility(prepared, validation_support, holdout_support, comparison, metrics, baseline):
    reasons = []
    if prepared["synthetic"]:
        reasons.append("Built-in synthetic data supports demonstration only.")
    if not prepared["contract"].confirmed:
        reasons.append("Confirm feature timing, label meaning and complete outcome coverage.")
    if prepared["strategy"] != "chronological" or prepared["customer_id"] is None:
        reasons.append("Eligibility requires chronological evaluation with mapped customer IDs.")
    if min(*validation_support.values(), *holdout_support.values()) < MIN_CUSTOMERS_PER_CLASS:
        reasons.append(f"Validation and holdout each need at least {MIN_CUSTOMERS_PER_CLASS} distinct customers per class.")
    if comparison["CV AP gain"] < MIN_AP_GAIN or metrics["average_precision"] - baseline["average_precision"] < MIN_AP_GAIN:
        reasons.append("Average precision must beat the baseline by at least 0.05 in validation and holdout.")
    if metrics["brier"] >= baseline["brier"]:
        reasons.append("Held-out probability scores must have lower Brier loss than the prevalence baseline.")
    if metrics["recall"] <= 0 or metrics["precision"] <= baseline["average_precision"]:
        reasons.append("At the selected threshold, the holdout must detect churners above the baseline precision.")
    return {"eligible": not reasons, "reasons": reasons}


def _date_span(values):
    if values is None:
        return None
    return [values.min().date().isoformat(), values.max().date().isoformat()]


def _metadata(prepared, name, pipeline, threshold, validation_support, holdout_support, eligibility):
    contract = {
        key: value.isoformat() if key in {"snapshot_cutoff", "labels_through"} and value is not None else value
        for key, value in asdict(prepared["contract"]).items()
    }
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    positive_label = prepared["positive_label"]
    if hasattr(positive_label, "item"):
        positive_label = positive_label.item()
    if not isinstance(positive_label, (str, int, float, bool)):
        positive_label = str(positive_label)
    return {
        "schema_version": 1,
        "run_id": uuid4().hex,
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "algorithm": name,
        "model_class": type(estimator).__name__,
        "library_versions": {package: version(package) for package in ("scikit-learn", "xgboost", "pandas", "numpy")},
        "target": {"column": prepared["target"], "positive_value": positive_label, "positive_class": 1},
        "customer_id_column": prepared["customer_id"],
        "training_contract": contract,
        "synthetic": prepared["synthetic"],
        "features": [
            {"name": column, "kind": "numeric" if column in preprocessor.numeric_ else "categorical"}
            for column in preprocessor.features_
        ],
        "excluded_features": preprocessor.dropped_,
        "validation": {
            "strategy": prepared["strategy"],
            "folds": len(prepared["cv_folds"]),
            "development_rows": len(prepared["X_train"]),
            "holdout_rows": len(prepared["X_test"]),
            "development_cutoffs": _date_span(prepared["observations_train"]),
            "holdout_cutoffs": _date_span(prepared["observations_test"]),
            "validation_customers_by_class": validation_support,
            "holdout_customers_by_class": holdout_support,
            "random_seed": RANDOM_SEED,
            "selection_metric": "mean validation average precision",
        },
        "threshold": {"value": threshold, "selection": "maximum out-of-fold F1; highest threshold on ties"},
        "probability_output": "uncalibrated model scores",
        "probability_calibration": {"fitted": False, "assessment_data": "holdout"},
        "scoring_eligibility": {
            **eligibility,
            "minimum_customers_per_class": MIN_CUSTOMERS_PER_CLASS,
            "minimum_average_precision_gain": MIN_AP_GAIN,
        },
    }


def train_models(prepared):
    X_train, y_train = prepared["X_train"], prepared["y_train"]
    folds = prepared["cv_folds"]
    baseline_ap_cv = float(np.mean([y_train.iloc[valid].mean() for _, valid in folds]))
    summaries = []
    candidates = {}
    for name, model in get_models().items():
        pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", model)])
        out_of_fold = np.full(len(y_train), np.nan)
        average_precision = []
        for fit, valid in folds:
            fitted = clone(pipeline).fit(X_train.iloc[fit], y_train.iloc[fit])
            scores = fitted.predict_proba(X_train.iloc[valid])[:, 1]
            out_of_fold[valid] = scores
            average_precision.append(average_precision_score(y_train.iloc[valid], scores))
        cv_ap = float(np.mean(average_precision))
        summaries.append({
            "Model": name,
            "CV Average Precision": cv_ap,
            "CV Standard Deviation": float(np.std(average_precision)),
            "CV Baseline AP": baseline_ap_cv,
            "CV AP gain": cv_ap - baseline_ap_cv,
        })
        candidates[name] = (pipeline, out_of_fold)

    comparison = pd.DataFrame(summaries).sort_values(
        "CV Average Precision", ascending=False, kind="stable", ignore_index=True,
    )
    winner = comparison.iloc[0]
    best_model_name = winner["Model"]
    best_model, out_of_fold = candidates[best_model_name]
    validated = np.isfinite(out_of_fold)
    validation_labels = y_train.iloc[validated]
    threshold, validation_f1 = select_threshold(validation_labels, out_of_fold[validated])
    best_model.fit(X_train, y_train)

    # Only the frozen pipeline and threshold may see the holdout.
    X_test, y_test = prepared["X_test"], prepared["y_test"]
    probabilities = best_model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    prevalence = float(y_train.mean())
    baseline_probabilities = np.full(len(y_test), prevalence)
    baseline_predictions = (baseline_probabilities >= 0.5).astype(int)
    baseline = {
        "training_prevalence": prevalence,
        "average_precision": average_precision_score(y_test, baseline_probabilities),
        "brier": brier_score_loss(y_test, baseline_probabilities),
        "log_loss": log_loss(y_test, baseline_probabilities),
        "accuracy": accuracy_score(y_test, baseline_predictions),
    }
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "average_precision": average_precision_score(y_test, probabilities),
        "brier": brier_score_loss(y_test, probabilities),
        "log_loss": log_loss(y_test, probabilities),
    }

    groups_train = prepared["groups_train"]
    validation_support = _customer_support(
        validation_labels, groups_train.iloc[validated] if groups_train is not None else None,
    )
    holdout_support = _customer_support(y_test, prepared["groups_test"])
    eligibility = scoring_eligibility(
        prepared, validation_support, holdout_support, winner, metrics, baseline,
    )
    return {
        "best_model_name": best_model_name,
        "best_model": best_model,
        "comparison": comparison,
        "metrics": metrics,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]),
        "probabilities": probabilities,
        "predictions": predictions,
        "y_test": y_test,
        "baseline": baseline,
        "threshold": threshold,
        "validation_f1": validation_f1,
        "validation_rows": int(validated.sum()),
        "calibration": reliability_table(y_test, probabilities),
        "metadata": _metadata(
            prepared, best_model_name, best_model, threshold, validation_support, holdout_support, eligibility,
        ),
    }
