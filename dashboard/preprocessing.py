from datetime import date
from hashlib import sha256

import streamlit as st

from src.demo_data import DEMO_CUTOFF_COLUMN, DEMO_HORIZON_DAYS, DEMO_LABELS_THROUGH
from src.training_contract import MAX_HORIZON_DAYS, TrainingContract


STRATEGY_LABELS = {
    "stratified": "Stratified by churn class",
    "customer-grouped": "Grouped by customer and stratified where possible",
    "chronological": "Chronological with a label-window gap",
}


def render_training_contract(columns, dataset_key, target, positive_label, *, known_demo_labels):
    st.subheader("Training data contract")
    st.write(
        "Each row describes a customer at an observation cutoff. Use features available "
        "by that cutoff. A positive label means churn occurred after the cutoff and "
        "within the prediction horizon. A negative label requires complete follow-up "
        "through the end of that same window."
    )
    if known_demo_labels and DEMO_CUTOFF_COLUMN in columns:
        st.caption(f"The built-in labels use a fixed {DEMO_HORIZON_DAYS}-day horizon and the observation_date column.")
        return TrainingContract(
            observation_column=DEMO_CUTOFF_COLUMN, horizon_days=DEMO_HORIZON_DAYS,
            labels_through=DEMO_LABELS_THROUGH, confirmed=True,
            verified_label_horizon_days=DEMO_HORIZON_DAYS,
        )

    label_key = sha256(repr((target, positive_label)).encode()).hexdigest()
    prefix = f"{dataset_key}_contract_{label_key}"
    observation_column = st.selectbox(
        "Observation cutoff column",
        options=[None, *columns],
        index=0,
        format_func=lambda column: column if column is not None else "No cutoff column",
        help="Choose the snapshot date, recorded as YYYY-MM-DD or an Excel date.",
        key=f"{prefix}_column",
    )
    date_limits = {"min_value": date(1678, 1, 1), "max_value": date(2261, 12, 31)}
    snapshot_cutoff = None
    if observation_column is None:
        snapshot_cutoff = st.date_input(
            "Shared observation cutoff", value=None, key=f"{prefix}_snapshot", **date_limits,
            help="Optional for a single historical snapshot. Leave blank for exploratory training.",
        )
    horizon = st.number_input(
        "Prediction horizon in days", min_value=1, max_value=MAX_HORIZON_DAYS, step=1,
        value=None, key=f"{prefix}_horizon",
    )
    labels_through = None
    if observation_column is not None or snapshot_cutoff is not None:
        labels_through = st.date_input(
            "Labels complete through",
            value=None, key=f"{prefix}_coverage", **date_limits,
            help="Last date with known churn outcomes. Rows that need more follow-up are excluded.",
        )
    label_horizon = None
    confirmed = False
    if horizon is not None:
        label_horizon = st.number_input(
            "Horizon used to generate the selected labels (days)", min_value=1,
            max_value=MAX_HORIZON_DAYS, step=1, value=None, key=f"{prefix}_label_horizon",
            help="Enter the window defined by the source label. Regenerate labels before using a different window.",
        )
        if label_horizon == horizon:
            confirmed = st.checkbox(
                f"I verified the selected label and cutoff for the {horizon}-day window, "
                "and confirmed feature timing and outcome coverage",
                key=f"{prefix}_confirmed_{observation_column}_{snapshot_cutoff}_{horizon}_{labels_through}",
            )
    if observation_column is None:
        st.caption("A shared or unknown cutoff supports exploratory evaluation. Multiple dates are needed to test future performance.")
    return TrainingContract(
        observation_column=observation_column, snapshot_cutoff=snapshot_cutoff, horizon_days=horizon,
        labels_through=labels_through, confirmed=confirmed, verified_label_horizon_days=label_horizon,
    )


def render_preprocessing(mapping, prepared, error):
    st.divider()
    st.header("Data preprocessing")
    if mapping["mode"] == "analytical":
        st.info("Analytical mode is active. Supervised training requires historical churn labels.")
        return

    if error is not None:
        st.error(error)
        return

    st.subheader("Rows and validation design")
    col1, col2, col3 = st.columns(3)
    col1.metric("Development rows", f"{len(prepared['X_train']):,}")
    col2.metric("Held-out rows", f"{len(prepared['X_test']):,}")
    col3.metric("Eligible historical churn", f"{prepared['churn_rate']:.2%}")
    st.caption(STRATEGY_LABELS[prepared["strategy"]])

    excluded = {
        "duplicate": prepared["duplicates_removed"],
        "missing-label": prepared["missing_targets_removed"],
        "incomplete follow-up": prepared["immature_rows_removed"],
        "holdout gap or customer overlap": prepared["holdout_gap_removed"],
    }
    summary = ", ".join(f"{count:,} {reason}" for reason, count in excluded.items() if count)
    if summary:
        st.caption(f"Rows excluded from development and holdout ({summary}).")

    if prepared["strategy"] == "chronological":
        development_end = prepared["observations_train"].max().date()
        holdout_start = prepared["observations_test"].min().date()
        st.caption(
            f"Latest development cutoff {development_end:%Y-%m-%d}. "
            f"First held-out cutoff {holdout_start:%Y-%m-%d}."
        )
    if mapping["customer_id"] is None:
        st.warning("Map customer IDs to verify that the same customer does not appear on both sides of a split.")
    st.caption(
        f"{len(prepared['features'])} candidate features. Each fold learns which features to keep, "
        "how to fill missing values, and how to encode categories from its fitting rows."
    )
