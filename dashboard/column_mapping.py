
import streamlit as st

from src.column_mapper import (
    suggest_columns,
    suggest_features
)


def render_column_mapping(df, dataset_key, unique_counts):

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

    # Predictive feature selection
    available_features = [
        column
        for column in df.columns
        if column not in [customer_id, churn_target]
    ]

    default_features = suggest_features(
        df,
        customer_id,
        churn_target,
        unique_counts=unique_counts,
    )

    selected_features = st.multiselect(
        "Select Relevant Features",
        options=available_features,
        default=default_features,
        key=(
            f"{dataset_key}_features_"
            f"{customer_id}_{churn_target}"
        )
    )

    st.warning(
        "Review the suggested features. Exclude "
        "personal information, identifiers and "
        "information recorded after customer churn."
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
