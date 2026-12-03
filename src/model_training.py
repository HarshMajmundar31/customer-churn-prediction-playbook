
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


def get_models():

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1
        )
    }


def train_models(prepared):

    X_train = prepared["X_train"]
    X_test = prepared["X_test"]

    y_train = prepared["y_train"]
    y_test = prepared["y_test"]

    preprocessor = prepared["preprocessor"]

    # Resource limits for the initial prototype
    if prepared["usable_rows"] > 20000:
        raise ValueError(
            "Model training currently supports "
            "a maximum of 20,000 usable records."
        )

    if X_train.shape[1] > 50:
        raise ValueError(
            "Select a maximum of 50 model features."
        )

    models = get_models()

    results = []

    pipelines = {}

    # Cross-validation using training data only
    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    for name, model in models.items():

        pipeline = Pipeline([
            (
                "preprocessor",
                clone(preprocessor)
            ),
            (
                "model",
                model
            )
        ])

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="average_precision",
            n_jobs=1,
            error_score="raise"
        )

        if not np.isfinite(scores).all():
            raise ValueError(
                f"Invalid validation scores for {name}."
            )

        results.append({
            "Model": name,
            "CV Average Precision": float(scores.mean()),
            "CV Standard Deviation": float(scores.std())
        })

        pipelines[name] = pipeline

    # Rank models using cross-validation performance
    comparison = (
        pd.DataFrame(results)
        .sort_values(
            "CV Average Precision",
            ascending=False
        )
        .reset_index(drop=True)
    )

    best_model_name = comparison.loc[0, "Model"]

    best_model = pipelines[best_model_name]

    # Train selected model using all training records
    best_model.fit(X_train, y_train)

    # Evaluate the selected model on held-out test data
    probabilities = best_model.predict_proba(X_test)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(
            y_test,
            predictions
        ),

        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_test,
            probabilities
        ),

        "average_precision": average_precision_score(
            y_test,
            probabilities
        )
    }

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    return {
        "best_model_name": best_model_name,
        "best_model": best_model,
        "comparison": comparison,
        "metrics": metrics,
        "confusion_matrix": matrix,
        "probabilities": probabilities,
        "predictions": predictions,
        "y_test": y_test,
        "baseline_ap": float(y_test.mean()),
        "threshold": 0.5
    }
