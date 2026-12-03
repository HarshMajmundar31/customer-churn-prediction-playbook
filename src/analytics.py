
import numpy as np
import pandas as pd

from src.column_mapper import (
    COLUMN_ALIASES,
    normalize_column
)


def prepare_analytics_data(df, mapping):

    data = df.drop_duplicates().reset_index(drop=True)

    target = mapping["churn_target"]
    positive_label = mapping["positive_label"]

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

    features = [
        column
        for column in mapping["features"]
        if normalize_column(column)
        not in blocked_columns
    ]

    numeric_features = [
        column
        for column in features
        if pd.api.types.is_numeric_dtype(data[column])
        and not pd.api.types.is_bool_dtype(data[column])
    ]

    categorical_features = [
        column
        for column in features
        if column not in numeric_features
    ]

    # Clean invalid numerical values
    for column in numeric_features:

        data[column] = (
            pd.to_numeric(
                data[column],
                errors="coerce"
            )
            .replace([np.inf, -np.inf], np.nan)
        )

    churn_labels = None

    if target is not None:

        churn_labels = (
            data[target]
            .eq(positive_label)
            .fillna(False)
            .astype(float)
            .where(data[target].notna())
        )

    return {
        "data": data,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "churn_labels": churn_labels
    }


def calculate_overview(analytics):

    data = analytics["data"]
    labels = analytics["churn_labels"]

    overview = {
        "total_records": len(data)
    }

    if labels is not None:

        overview.update({
            "churned": int(labels.sum()),
            "retained": int((labels == 0).sum()),
            "unknown": int(labels.isna().sum()),
            "churn_rate": float(labels.mean() * 100)
        })

    return overview


def calculate_churn_by_group(groups, labels):

    grouped_data = pd.DataFrame({
        "Segment": groups,
        "Churn": labels
    })

    grouped_data = grouped_data.dropna(
        subset=["Segment", "Churn"]
    )

    summary = (
        grouped_data
        .groupby("Segment", observed=True)
        .agg(
            Records=("Churn", "count"),
            Churned=("Churn", "sum")
        )
        .reset_index()
    )

    summary["Churn Rate (%)"] = (
        summary["Churned"]
        / summary["Records"]
        * 100
    ).round(2)

    summary["Segment"] = (
        summary["Segment"].astype(str)
    )

    # Exclude very small groups
    summary = summary[
        summary["Records"] >= 10
    ]

    return summary


def calculate_numerical_segments(data, column, labels):

    values = data[column]

    if values.nunique() < 2:
        return pd.DataFrame()

    groups = pd.qcut(
        values,
        q=5,
        duplicates="drop"
    )

    return calculate_churn_by_group(
        groups,
        labels
    )


def calculate_categorical_segments(data, column, labels):

    groups = (
        data[column]
        .astype("string")
        .fillna("(Missing)")
    )

    # Limit visualization to the 10 largest categories
    top_categories = (
        groups.value_counts()
        .head(10)
        .index
    )

    groups = groups.where(
        groups.isin(top_categories)
    )

    return calculate_churn_by_group(
        groups,
        labels
    )


def calculate_correlation(data, numeric_features):

    selected = [
        column
        for column in numeric_features
        if data[column].nunique() > 1
    ][:12]

    return data[selected].corr(
        min_periods=10
    )
