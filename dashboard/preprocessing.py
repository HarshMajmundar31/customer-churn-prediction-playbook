import streamlit as st

def render_preprocessing(mapping, prepared, error):
    st.divider()

    st.header("⚙️ Data Preprocessing")

    st.write(
        "Prepare your customer dataset "
        "for machine learning."
    )

    if mapping["mode"] == "analytical":

        st.info(
            "Analytical mode is active. "
            "Supervised model training requires "
            "historical churn labels."
        )

        return None

    if error is not None:
        st.error(error)
        return

    st.success(
        "Dataset preparation completed successfully!"
    )

    # Cleaning summary
    st.subheader("Data Cleaning Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Usable Records",
        f"{prepared['usable_rows']:,}"
    )

    col2.metric(
        "Duplicates Removed",
        prepared["duplicates_removed"]
    )

    col3.metric(
        "Missing Labels Removed",
        prepared["missing_targets_removed"]
    )

    if prepared["empty_features_removed"]:

        st.warning(
            "Empty features removed: "
            + ", ".join(
                prepared["empty_features_removed"]
            )
        )

    # Training and testing split
    st.subheader("Training and Testing Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Training Records",
        f"{len(prepared['X_train']):,}"
    )

    col2.metric(
        "Testing Records",
        f"{len(prepared['X_test']):,}"
    )

    col3.metric(
        "Historical Churn Rate",
        f"{prepared['churn_rate']:.2%}"
    )

    st.progress(0.8)

    st.caption(
        "80% training data | 20% testing data"
    )

    st.subheader("Selected Model Features")

    for feature in prepared["features"]:

        st.write(f"• {feature}")

    if mapping["customer_id"] is None:

        st.warning(
            "No customer identifier was selected. "
            "Repeated customers across training and "
            "testing sets cannot be ruled out."
        )

    st.success(
        "Dataset is ready for the initial "
        "machine learning training stage."
    )
