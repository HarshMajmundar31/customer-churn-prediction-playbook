import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from src.model_training import train_models
from src.training_contract import DatasetPreparationError


def render_model_dashboard(prepared, dataset_key):
    st.divider()
    st.header("Train and evaluate churn models")
    st.write(
        "Compare Logistic Regression, Random Forest and XGBoost on development folds. "
        "The final evaluation uses a separate set of records."
    )
    if st.button("Train and Compare Models", type="primary", key=f"{dataset_key}_train"):
        st.session_state.pop("model_results", None)
        try:
            with st.spinner("Comparing models and evaluating the selected model..."):
                st.session_state["model_results"] = train_models(prepared)
        except DatasetPreparationError as error:
            st.error(str(error))
        except Exception:
            st.error("Training could not complete. Review the dataset and selected features.")

    results = st.session_state.get("model_results")
    if results is None:
        return

    metadata = results["metadata"]
    evaluation = metadata["validation"]
    st.success(f"Selected model: {results['best_model_name']}")
    if metadata["synthetic"]:
        st.caption("This evaluation uses fictional customers and demonstrates how the workflow behaves.")

    eligibility = metadata["scoring_eligibility"]
    if eligibility["eligible"]:
        st.info("Passes this workspace's scoring checks. Validate on fresh customer cohorts before business use.")
    else:
        st.warning("Exploratory only. This model does not qualify for scoring.")
        for reason in eligibility["reasons"]:
            st.write(f"? {reason}")

    st.subheader("Development results")
    st.caption(
        "Average precision measures how well the model ranks customers who churned. "
        "The baseline gives every record the same score. Higher average precision is better."
    )
    comparison = results["comparison"].rename(columns={
        "CV Average Precision": "Average precision",
        "CV Standard Deviation": "Fold standard deviation",
        "CV Baseline AP": "Baseline average precision",
        "CV AP gain": "Gain over baseline",
    })
    st.dataframe(
        comparison.round(3), hide_index=True,
        alt="Average precision for each candidate and the constant-score baseline",
    )

    fig = px.bar(comparison, x="Model", y="Average precision", error_y="Fold standard deviation")
    fig.add_hline(y=comparison["Baseline average precision"].iloc[0], line_dash="dash", annotation_text="Baseline")
    fig.update_yaxes(range=[0, 1])
    st.plotly_chart(fig, key=f"{dataset_key}_comparison", alt="Development ranking by average precision and fold variability")

    threshold = results["threshold"]
    st.caption(
        f"Decision threshold {threshold:.3f}. It balances precision and recall by maximizing F1 "
        f"on {results['validation_rows']:,} development records scored outside their fitting folds "
        f"(F1 {results['validation_f1']:.3f})."
    )

    st.subheader("Held-out results")
    if evaluation["holdout_cutoffs"]:
        start, end = evaluation["holdout_cutoffs"]
        st.caption(f"{evaluation['holdout_rows']:,} records with observation cutoffs from {start} to {end}.")
    else:
        st.caption(f"{evaluation['holdout_rows']:,} held-out records.")

    st.caption("If you change features after reviewing this holdout, confirm the result on a fresh customer cohort.")

    metrics = results["metrics"]
    baseline = results["baseline"]
    columns = st.columns(3)
    columns[0].metric("Precision", f"{metrics['precision']:.1%}", help="Share of flagged customers who churned.")
    columns[1].metric("Recall", f"{metrics['recall']:.1%}", help="Share of churned customers the model flagged.")
    columns[2].metric("Average precision", f"{metrics['average_precision']:.3f}")
    st.caption(
        f"The baseline assigns every customer the development churn rate ({baseline['training_prevalence']:.1%}) "
        "and uses the development majority class for accuracy."
    )
    st.dataframe(
        pd.DataFrame({
            "Metric": ["Average precision", "Accuracy", "Brier loss", "Log loss", "F1", "ROC AUC"],
            "Selected model": [metrics["average_precision"], metrics["accuracy"], metrics["brier"],
                               metrics["log_loss"], metrics["f1_score"], metrics["roc_auc"]],
            "Baseline": [baseline["average_precision"], baseline["accuracy"], baseline["brier"],
                         baseline["log_loss"], None, 0.5],
        }).round(3),
        hide_index=True,
        alt="Selected model compared with the development prevalence and majority-class baselines",
    )
    counts = pd.DataFrame(
        results["confusion_matrix"],
        index=["Stayed", "Churned"],
        columns=["Below threshold", "Flagged"],
    ).rename_axis("Actual outcome")
    st.table(counts, alt="Counts of stayed and churned customers flagged or missed at the selected threshold")

    st.subheader("Probability reliability")
    st.warning(
        "Model scores are uncalibrated. Treat 0.70 as a model score. "
        "Estimating a 70% chance of churn requires separate calibration and validation. "
        "This chart assesses the raw scores on the holdout."
    )
    st.caption(
        "Compare the average score with the observed churn rate in each score band. "
        "The diagonal represents agreement. Small groups give noisy estimates. "
        "Lower Brier loss and log loss indicate better probability scoring on this holdout."
    )
    fig = px.scatter(
        results["calibration"], x="Average score", y="Observed churn rate", size="Records",
        hover_data=["Records"], range_x=[0, 1], range_y=[0, 1],
    )
    fig.add_shape(
        type="line", x0=0, x1=1, y0=0, y1=1,
        line={"color": "#A5B4FC", "width": 2, "dash": "dash"},
    )
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(tickformat=".0%")
    st.plotly_chart(
        fig, key=f"{dataset_key}_reliability",
        alt="Observed churn rate versus average model score, with marker size showing the number of records",
    )
    st.dataframe(
        results["calibration"].drop(columns="Bin").round(3), hide_index=True,
        alt="Mean model score, observed churn rate and record count per probability band",
    )

    with st.expander("Ranking curves"):
        _render_ranking_curves(results, dataset_key)
    with st.expander("Training details"):
        st.write(
            f"Validation folds: {evaluation['folds']}. "
            f"Held-out customers by outcome: {evaluation['holdout_customers_by_class']['1']} churned, "
            f"{evaluation['holdout_customers_by_class']['0']} stayed."
            if metadata["customer_id_column"] is not None
            else f"Validation folds: {evaluation['folds']}. Customer-level counts require a mapped ID."
        )
        st.dataframe(
            pd.DataFrame(metadata["features"]).rename(columns={"name": "Feature", "kind": "Type"}),
            hide_index=True, alt="Required features and their fitted types",
        )
        if metadata["excluded_features"]:
            st.dataframe(
                pd.DataFrame(metadata["excluded_features"].items(), columns=["Excluded feature", "Reason"]),
                hide_index=True, alt="Features excluded when fitting the final pipeline",
            )


def _render_ranking_curves(results, dataset_key):
    labels, scores = results["y_test"], results["probabilities"]
    fpr, tpr, _ = roc_curve(labels, scores)
    roc = go.Figure(go.Scatter(x=fpr, y=tpr, mode="lines", name="Selected model"))
    roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random ranking", line_dash="dash"))
    roc.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
    st.plotly_chart(roc, key=f"{dataset_key}_roc", alt="Held-out true positive rate versus false positive rate")

    precision, recall, _ = precision_recall_curve(labels, scores)
    pr = go.Figure(go.Scatter(x=recall, y=precision, mode="lines", name="Selected model"))
    pr.add_hline(y=results["baseline"]["average_precision"], line_dash="dash", annotation_text="Constant score")
    pr.update_layout(title="Precision-recall curve", xaxis_title="Recall", yaxis_title="Precision")
    st.plotly_chart(pr, key=f"{dataset_key}_pr", alt="Held-out precision versus recall at different score cutoffs")
