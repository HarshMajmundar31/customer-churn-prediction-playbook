
import streamlit as st

from dashboard.preprocessing import render_training_contract

from src.column_mapper import (
    suggest_columns,
    suggest_features
)
from src.data_preprocessor import blocked_feature
from src.demo_data import DEMO_POSITIVE_LABEL, DEMO_TARGET_COLUMN
from src.training_contract import TrainingContract


def render_column_mapping(df, dataset_key, unique_counts, *, synthetic=False):

    st.header("Column Mapping")

    st.write(
        "Help ChurnIQ understand the structure "
        "of your customer dataset."
    )

    suggestions = suggest_columns(df)

    columns = [None] + df.columns.tolist()

    # Customer identifier
    customer_id = st.selectbox(
        "Customer ID Column",
        options=columns,
        index=columns.index(
            suggestions["customer_id"]
        ),
        format_func=lambda x: (
            "No customer ID" if x is None else x
        ),
        key=f"{dataset_key}_customer_id"
    )

    # Churn target options
    target_options = [None] + [
        column
        for column in df.columns
        if column != customer_id
    ]

    suggested_target = suggestions["churn_target"]

    if suggested_target not in target_options:
        suggested_target = None

    churn_target = st.selectbox(
        "Churn Target Column",
        options=target_options,
        index=target_options.index(
            suggested_target
        ),
        format_func=lambda x: (
            "No churn labels" if x is None else x
        ),
        key=f"{dataset_key}_target_{customer_id}"
    )

    positive_label = None

    # Identify the positive churn label
    if churn_target is not None:

        target_values = (
            df[churn_target]
            .dropna()
            .unique()
            .tolist()
        )

        if len(target_values) != 2:

            st.error(
                "The churn target must contain "
                "exactly two distinct non-missing values."
            )

            return None

        positive_label = st.selectbox(
            "Which value represents a churned customer?",
            options=target_values,
            index=None,
            placeholder="Select the churned value",
            key=f"{dataset_key}_label_{churn_target}"
        )

        if positive_label is None:

            st.info(
                "Select the value that means "
                "the customer has churned."
            )

            return None

        st.success(
            "Predictive mode is available, "
            "subject to further data validation."
        )

        st.write("Target Distribution")

        st.dataframe(
            df[churn_target]
            .value_counts(dropna=False)
            .rename_axis("Target Value")
            .reset_index(name="Records"),
            hide_index=True,
            alt="Record counts by selected churn label"
        )

    else:

        st.info(
            "Analytical Mode: No historical churn "
            "labels have been selected. Supervised "
            "churn prediction is unavailable."
        )

    contract = TrainingContract()
    available_features = [
        column for column in df.columns if column not in {customer_id, churn_target}
    ]
    if churn_target is not None:
        known_demo_labels = synthetic and churn_target == DEMO_TARGET_COLUMN and positive_label == DEMO_POSITIVE_LABEL
        contract = render_training_contract(
            available_features, dataset_key, churn_target, positive_label, known_demo_labels=known_demo_labels,
        )
        available_features = [
            column for column in available_features
            if column != contract.observation_column and not blocked_feature(column)
        ]
        default_features = available_features
    else:
        default_features = suggest_features(
            df, customer_id, churn_target, unique_counts=unique_counts,
        )

    selected_features = st.multiselect(
        "Select Relevant Features",
        options=available_features,
        default=default_features,
        key=(
            f"{dataset_key}_features_"
            f"{customer_id}_{churn_target}_{contract.observation_column}"
        )
    )

    st.warning(
        "Review the suggested features. Exclude "
        "personal information, identifiers and "
        "information unavailable at the observation cutoff."
    )

    if not selected_features:

        st.warning(
            "Select at least one relevant feature."
        )

        return None

    mapping = {
        "customer_id": customer_id,
        "churn_target": churn_target,
        "positive_label": positive_label,
        "features": selected_features,
        "training_contract": contract,
        "synthetic": synthetic,
        "mode": (
            "predictive"
            if churn_target is not None
            else "analytical"
        )
    }

    # Mapping summary
    st.subheader("Mapping Summary")

    col1, col2 = st.columns(2)

    col1.metric(
        "Selected Features",
        len(selected_features)
    )

    col2.metric(
        "Analysis Mode",
        mapping["mode"].title()
    )

    st.success("Column mapping is ready for review.")

    return mapping
