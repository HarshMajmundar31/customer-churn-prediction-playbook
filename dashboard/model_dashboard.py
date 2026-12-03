
import hashlib

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve
)

from src.model_training import train_models


def render_model_dashboard(prepared, mapping, dataset_key):

    st.divider()

    st.header("🤖 Automated Machine Learning")

    st.write(
        "Train and compare machine learning models "
        "using your organization's customer dataset."
    )

    st.caption(
        "Models are selected using training-data "
        "cross-validation and evaluated on held-out records."
    )

    # Identify the dataset and selected configuration
    configuration = repr((
        dataset_key,
        mapping["customer_id"],
        mapping["churn_target"],
        mapping["positive_label"],
        tuple(mapping["features"])
    ))

    signature = hashlib.sha256(
        configuration.encode("utf-8")
    ).hexdigest()

    # Clear outdated training results
    if st.session_state.get("model_signature") != signature:

        st.session_state.pop("model_results", None)

        st.session_state["model_signature"] = signature

    # Train only when explicitly requested
    if st.button(
        "Train and Compare Models",
        type="primary",
        key=f"{signature}_train"
    ):

        st.session_state.pop("model_results", None)

        try:

            with st.spinner(
                "Training Logistic Regression, "
                "Random Forest and XGBoost..."
            ):

                st.session_state["model_results"] = (
                    train_models(prepared)
                )

        except Exception:

            st.error(
                "Model training failed. Check your "
                "dataset, selected features and "
                "available system resources."
            )

            return None

    results = st.session_state.get("model_results")

    if results is None:

        st.info(
            "Click Train and Compare Models to begin."
        )

        return None

    st.success("Model training completed successfully!")

    # Model comparison
    st.subheader("Model Comparison")

    comparison = results["comparison"]

    st.dataframe(
        comparison.round(4),
        hide_index=True,
        alt="Cross-validation average precision and variability by model"
    )

    fig = px.bar(
        comparison,
        x="Model",
        y="CV Average Precision",
        color="Model",
        title="Cross-Validation Model Performance"
    )

    fig.update_yaxes(range=[0, 1])

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        key=f"{signature}_comparison",
        alt="Average precision across training folds for each candidate model"
    )

    # Best model
    st.subheader("🏆 Selected Model")

    st.success(results["best_model_name"])

    metrics = results["metrics"]

    # Evaluation metrics
    st.subheader("Held-out Test Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    col2.metric(
        "Precision",
        f"{metrics['precision']:.2%}"
    )

    col3.metric(
        "Recall",
        f"{metrics['recall']:.2%}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "F1 Score",
        f"{metrics['f1_score']:.3f}"
    )

    col2.metric(
        "ROC-AUC",
        f"{metrics['roc_auc']:.3f}"
    )

    col3.metric(
        "Average Precision",
        f"{metrics['average_precision']:.3f}"
    )

    st.caption(
        "Classification metrics use an initial "
        "decision threshold of 0.50."
    )

    # Compare against a simple baseline
    st.subheader("Baseline Comparison")

    st.write(
        f"Test-set churn prevalence: "
        f"{results['baseline_ap']:.2%}"
    )

    st.write(
        f"Model average precision: "
        f"{metrics['average_precision']:.3f}"
    )

    if metrics["average_precision"] <= results["baseline_ap"]:

        st.warning(
            "The model does not outperform the "
            "simple average-precision baseline. "
            "Do not rely on its predictions."
        )

    else:

        st.info(
            "The model exceeds the simple baseline. "
            "Further validation is required before "
            "using predictions for business decisions."
        )

    # Confusion matrix
    st.subheader("Confusion Matrix")

    matrix = results["confusion_matrix"]

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual Non-churned", "Actual Churned"],
        columns=[
            "Predicted Non-churned",
            "Predicted Churned"
        ]
    )

    fig = px.imshow(
        matrix_df,
        text_auto=True,
        color_continuous_scale="Blues"
    )

    st.plotly_chart(
        fig,
        key=f"{signature}_matrix",
        alt="Held-out counts by actual and predicted churn status"
    )

    # ROC curve
    st.subheader("ROC Curve")

    fpr, tpr, _ = roc_curve(
        results["y_test"],
        results["probabilities"]
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name="Selected Model"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(dash="dash")
        )
    )

    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=450
    )

    st.plotly_chart(
        fig,
        key=f"{signature}_roc",
        alt="Held-out true positive rate versus false positive rate"
    )

    # Precision-recall curve
    st.subheader("Precision-Recall Curve")

    precision, recall, _ = precision_recall_curve(
        results["y_test"],
        results["probabilities"]
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name="Selected Model"
        )
    )

    fig.add_hline(
        y=results["baseline_ap"],
        line_dash="dash",
        annotation_text="Baseline"
    )

    fig.update_layout(
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=450
    )

    st.plotly_chart(
        fig,
        key=f"{signature}_pr",
        alt="Held-out precision versus recall"
    )

    st.warning(
        "Model performance depends on data quality, "
        "historical labels and feature availability. "
        "Model probabilities are not necessarily "
        "calibrated real-world churn probabilities."
    )

    return results

