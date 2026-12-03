
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.column_mapper import COLUMN_ALIASES, normalize_column


class DatasetPreparationError(ValueError):
    """A validation error suitable for display in the workspace."""


def prepare_training_data(df, mapping):

    target = mapping["churn_target"]
    customer_id = mapping["customer_id"]
    features = mapping["features"]
    positive_label = mapping["positive_label"]

    if target is None:
        raise DatasetPreparationError(
            "Historical churn labels are required "
            "for supervised machine learning."
        )

    if not features:
        raise DatasetPreparationError("No features have been selected.")

    # Check for common sources of data leakage
    blocked_columns = {
        normalize_column(column)
        for column in COLUMN_ALIASES["churn_target"]
    }

    blocked_columns.update({
        "canceldate",
        "churndate",
        "terminationdate",
        "churnreason",
        "churnscore",
        "churnprobability"
    })

    unsafe_features = [
        column
        for column in features
        if column in [customer_id, target]
        or normalize_column(column) in blocked_columns
    ]

    if unsafe_features:
        raise DatasetPreparationError(
            "Remove the customer ID, churn outcome or known post-churn features."
        )

    # Work on a copy of the uploaded dataset
    data = df.copy()

    original_rows = len(data)

    # Remove exact duplicate records
    data = data.drop_duplicates()

    duplicates_removed = original_rows - len(data)

    # Remove records without historical churn labels
    missing_targets = int(data[target].isna().sum())

    data = data.dropna(subset=[target])

    # Check customer identifiers
    if customer_id is not None:

        if data[customer_id].isna().any():
            raise DatasetPreparationError(
                "The customer ID column contains missing values."
            )

        if data[customer_id].duplicated().any():
            raise DatasetPreparationError(
                "Repeated customer IDs detected. "
                "This version requires one record per customer."
            )

    # Validate the binary target
    target_values = data[target].unique()

    if len(target_values) != 2:
        raise DatasetPreparationError(
            "The churn target must have exactly two classes."
        )

    if positive_label not in target_values:
        raise DatasetPreparationError("Invalid positive churn label.")

    # Convert churn labels to 0 and 1
    y = (
        data[target] == positive_label
    ).astype(int)

    # Minimum class size for prototype testing
    if y.value_counts().min() < 10:
        raise DatasetPreparationError(
            "At least 10 records are required "
            "in each churn class for this prototype."
        )

    # Prepare selected features
    X = data[features].copy()

    for column in X.columns:

        if (
            pd.api.types.is_numeric_dtype(X[column])
            and not pd.api.types.is_bool_dtype(X[column])
        ):

            X[column] = (
                pd.to_numeric(
                    X[column],
                    errors="coerce"
                )
                .astype("float64")
                .replace(
                    [np.inf, -np.inf],
                    np.nan
                )
            )

        else:

            values = (
                X[column]
                .astype("string")
                .str.strip()
                .replace("", pd.NA)
                .astype(object)
            )

            X[column] = values.where(
                values.notna(),
                np.nan
            )

    # Remove features that contain no usable values
    empty_features = X.columns[
        X.isna().all()
    ].tolist()

    X = X.drop(columns=empty_features)

    if X.shape[1] == 0:
        raise DatasetPreparationError(
            "No usable features remain after preprocessing."
        )

    # Stratified training and testing split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "original_rows": original_rows,
        "usable_rows": len(X),
        "duplicates_removed": duplicates_removed,
        "missing_targets_removed": missing_targets,
        "empty_features_removed": empty_features,
        "features": X.columns.tolist(),
        "churn_rate": float(y.mean())
    }


def build_preprocessor(X_train):

    numeric_features = X_train.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = [
        column
        for column in X_train.columns
        if column not in numeric_features
    ]

    # Numerical preprocessing
    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="__missing__"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=5,
                max_categories=50
            )
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ])

    return preprocessor
