"""Validate training input and learn feature transformations within each fit."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.column_mapper import COLUMN_ALIASES, normalize_column
from src.demo_data import DEMO_CUTOFF_COLUMN, DEMO_HORIZON_DAYS, DEMO_POSITIVE_LABEL, DEMO_TARGET_COLUMN
from src.training_contract import DatasetPreparationError, TrainingContract, evaluation_splits


MAX_TRAINING_ROWS = 20_000
MAX_TRAINING_FEATURES = 50
BLOCKED_NAMES = {
    normalize_column(alias)
    for aliases in COLUMN_ALIASES.values()
    for alias in aliases
} | {
    "observationdate", "observationcutoff", "snapshotdate", "snapshotcutoff",
    "asofdate", "asof", "cutoffdate", "labelobservedthrough", "labelsobservedthrough",
    "terminationdate", "terminatedat", "cancellationdate", "cancellationreason",
    "closedat", "lastrefunddate", "finalstatus", "futurestatus", "eventdate",
    "name", "firstname", "lastname", "surname", "accountnumber", "recordid", "uuid", "guid",
}
BLOCKED_FRAGMENTS = (
    "churn", "cancel", "attrition", "postoutcome", "afteroutcome",
    "afterobservation", "aftercutoff", "retentionoutcome", "future",
    "email", "phone", "address", "fullname", "customername",
    "customerid", "userid", "accountid", "clientid", "subscriberid",
)


def blocked_feature(column):
    normalized = normalize_column(column)
    return (
        normalized in BLOCKED_NAMES
        or str(column).lower().strip().endswith(("_id", " id"))
        or any(part in normalized for part in BLOCKED_FRAGMENTS)
    )


def prepare_training_data(df, mapping):
    target = mapping["churn_target"]
    customer_id = mapping["customer_id"]
    features = list(mapping["features"])
    positive_label = mapping["positive_label"]
    contract = mapping.get("training_contract", TrainingContract())
    observation_column = contract.observation_column

    if target is None:
        raise DatasetPreparationError("Historical churn labels are required for supervised learning.")
    if not features or len(features) > MAX_TRAINING_FEATURES:
        raise DatasetPreparationError(f"Select between 1 and {MAX_TRAINING_FEATURES} model features.")
    if len(df) > MAX_TRAINING_ROWS:
        raise DatasetPreparationError(f"Use at most {MAX_TRAINING_ROWS:,} training records.")
    roles = [column for column in (target, customer_id, observation_column) if column is not None]
    if len(set(roles)) != len(roles) or any(column not in df for column in [*roles, *features]):
        raise DatasetPreparationError("Select distinct dataset columns for the training roles.")
    if len(set(features)) != len(features) or any(
        column in roles or blocked_feature(column) for column in features
    ):
        raise DatasetPreparationError("Remove identifier, cutoff, outcome and known post-outcome features.")

    synthetic = mapping.get("synthetic", False)
    if synthetic and contract.horizon_days is not None and (
        contract.horizon_days != DEMO_HORIZON_DAYS
        or observation_column != DEMO_CUTOFF_COLUMN
        or target != DEMO_TARGET_COLUMN
        or positive_label != DEMO_POSITIVE_LABEL
    ):
        raise DatasetPreparationError("The built-in demo labels are defined only for its original 30-day window.")

    # Ignore differences in columns unused by the training contract.
    data = df[[*roles, *features]].drop_duplicates().reset_index(drop=True)
    duplicates_removed = len(df) - len(data)
    missing_targets = int(data[target].isna().sum())
    data = data.dropna(subset=[target])
    observations = contract.observation_dates(data)
    immature = 0
    if observations is not None:
        mature = observations + pd.Timedelta(days=contract.horizon_days) <= pd.Timestamp(contract.labels_through)
        immature = int((~mature).sum())
        data, observations = data.loc[mature], observations.loc[mature]

    groups = None
    if customer_id is not None:
        groups = data[customer_id].astype("string").str.strip()
        if groups.isna().any() or groups.eq("").any():
            raise DatasetPreparationError("The customer ID column contains missing or blank values.")
        if observations is not None and pd.DataFrame(
            {"customer": groups, "cutoff": observations}
        ).duplicated().any():
            raise DatasetPreparationError("Use at most one labeled record per customer at each cutoff.")

    target_values = data[target].unique()
    if len(target_values) != 2 or positive_label not in target_values:
        raise DatasetPreparationError("The eligible data must contain two classes, including the selected churn value.")
    y = data[target].eq(positive_label).astype(int)
    if y.value_counts().min() < 10:
        raise DatasetPreparationError("At least 10 eligible records are required in each churn class.")

    strategy, development, test, folds, excluded = evaluation_splits(
        y, observations, groups, contract.horizon_days,
    )
    X = data[features]
    return {
        "X_train": X.iloc[development],
        "X_test": X.iloc[test],
        "y_train": y.iloc[development],
        "y_test": y.iloc[test],
        "groups_train": groups.iloc[development] if groups is not None else None,
        "groups_test": groups.iloc[test] if groups is not None else None,
        "observations_train": observations.iloc[development] if observations is not None else None,
        "observations_test": observations.iloc[test] if observations is not None else None,
        "cv_folds": folds,
        "strategy": strategy,
        "contract": contract,
        "target": target,
        "positive_label": positive_label,
        "customer_id": customer_id,
        "synthetic": synthetic,
        "original_rows": len(df),
        "usable_rows": len(y),
        "duplicates_removed": duplicates_removed,
        "missing_targets_removed": missing_targets,
        "immature_rows_removed": immature,
        "holdout_gap_removed": excluded,
        "features": features,
        "churn_rate": float(y.mean()),
    }


def _clean_category(values):
    text = values.astype("string").str.strip()
    text = text.mask(text.str.lower().isin({"", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}))
    return text.astype(object).where(text.notna(), np.nan)


def _clean_number(values):
    return pd.to_numeric(values, errors="coerce").astype("float64").replace([np.inf, -np.inf], np.nan)


def _copies_outcome(values, y):
    if y is None or values.nunique() != 2:
        return False
    present = values.notna().to_numpy()
    if present.mean() < 0.90:
        return False
    observed_outcomes = np.asarray(y)[present]
    counts = np.bincount(observed_outcomes, minlength=2)
    if counts.min() < 5:
        return False
    table = pd.crosstab(values.to_numpy()[present], observed_outcomes)
    return bool((table.ne(0).sum(axis=1) == 1).all())


class FoldPreprocessor(TransformerMixin, BaseEstimator):
    """Fit types, feature selection, imputers and encoders using fit rows only."""

    def fit(self, X, y=None):
        self.numeric_ = []
        self.categorical_ = []
        self.dropped_ = {}
        cleaned = pd.DataFrame(index=X.index)
        for column in X.columns:
            raw = _clean_category(X[column])
            numeric = _clean_number(raw)
            is_numeric = numeric.notna().any() and numeric.notna().equals(raw.notna())
            values = numeric if is_numeric else raw
            if values.nunique() < 2:
                self.dropped_[column] = "Missing or constant on fitting rows"
            elif _copies_outcome(values, y):
                self.dropped_[column] = "Binary feature mirrors the outcome on fitting rows"
            else:
                (self.numeric_ if is_numeric else self.categorical_).append(column)
                cleaned[column] = values

        self.features_ = [column for column in X if column in cleaned]
        if not self.features_:
            raise DatasetPreparationError("A fitting split has no usable features after leakage and quality checks.")
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=5, max_categories=50)),
        ])
        self.transformer_ = ColumnTransformer([
            ("numeric", numeric_pipeline, self.numeric_),
            ("categorical", categorical_pipeline, self.categorical_),
        ]).fit(cleaned)
        return self

    def transform(self, X):
        check_is_fitted(self, "transformer_")
        cleaned = pd.DataFrame(index=X.index)
        for column in self.features_:
            values = X[column]
            cleaned[column] = _clean_number(values) if column in self.numeric_ else _clean_category(values)
        return self.transformer_.transform(cleaned)


def build_preprocessor():
    return FoldPreprocessor()
