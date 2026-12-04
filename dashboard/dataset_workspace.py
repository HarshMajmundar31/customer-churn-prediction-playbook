import hashlib
import os
from pathlib import Path

import streamlit as st

from dashboard.analytics_dashboard import render_analytics
from dashboard.column_mapping import render_column_mapping
from dashboard.model_dashboard import render_model_dashboard
from dashboard.preprocessing import render_preprocessing
from src.analytics import prepare_analytics_data
from src.data_loader import DatasetError, MAX_FILE_BYTES, MAX_FILE_SIZE_MB, load_dataset
from src.data_preprocessor import prepare_training_data
from src.training_contract import DatasetPreparationError
from src.data_validator import validate_dataset
from src.demo_data import make_demo_dataset


DATASET_STATE = "workspace_dataset"


def _clear_model_state():
    st.session_state.pop("model_results", None)
    st.session_state.pop("model_signature", None)


def clear_dataset_state():
    dataset = st.session_state.pop(DATASET_STATE, None)
    if dataset is not None:
        prefix = dataset["key"] + "_"
        for key in list(st.session_state):
            if key.startswith(prefix):
                del st.session_state[key]
    _clear_model_state()


def local_uploads_enabled():
    return (
        os.getenv("CHURNIQ_LOCAL_UPLOADS") == "1"
        and st.get_option("server.address") in {"127.0.0.1", "::1", "localhost"}
    )


def _get_dataset(upload, *, demo=False):
    if not demo and upload is None:
        clear_dataset_state()
        return None

    if demo:
        key = "synthetic_demo"
    elif upload.size > MAX_FILE_BYTES:
        clear_dataset_state()
        st.error(f"Use a file up to {MAX_FILE_SIZE_MB} MB.")
        return None
    else:
        extension = Path(upload.name).suffix.lower()
        key = f"upload_{extension}_{hashlib.sha256(upload.getbuffer()).hexdigest()}"

    dataset = st.session_state.get(DATASET_STATE)
    if dataset is None or dataset["key"] != key:
        clear_dataset_state()
        dataset = {"key": key}
        with st.spinner("Processing dataset..."):
            try:
                df = make_demo_dataset() if demo else load_dataset(upload)
                report = validate_dataset(df)
                unique_counts = report["column_report"].set_index("Column")["Unique Values"].to_dict()
                dataset.update(df=df, report=report, unique_counts=unique_counts)
            except DatasetError as error:
                dataset["error"] = str(error)
            except Exception:
                dataset["error"] = "The dataset could not be processed."
        st.session_state[DATASET_STATE] = dataset

    if "error" in dataset:
        st.error(dataset["error"])
        return None
    return dataset


def _get_analysis(dataset, mapping):
    signature = (
        mapping["customer_id"], mapping["churn_target"],
        mapping["positive_label"], tuple(mapping["features"]), mapping["training_contract"],
    )
    if dataset.get("analysis_signature") != signature:
        _clear_model_state()
        dataset.pop("analysis", None)
        dataset.pop("analysis_signature", None)
        df = dataset["df"]
        analytics = prepare_analytics_data(df, mapping)
        prepared = None
        error = None
        if mapping["mode"] == "predictive":
            try:
                prepared = prepare_training_data(df, mapping)
            except DatasetPreparationError as exc:
                error = str(exc)
                prepared = None
        dataset["analysis_signature"] = signature
        dataset["analysis"] = (analytics, prepared, error)
    return dataset["analysis"]


def render_dataset_workspace():
    st.title("Dataset Workspace")

    if local_uploads_enabled():
        st.warning("Local development mode. Use synthetic or public datasets.")
        upload = st.file_uploader(
            "Upload Customer Dataset",
            type=["csv", "xlsx"],
            help="Supported formats: CSV and XLSX. Maximum 20 MB.",
            key="workspace_upload",
            on_change=clear_dataset_state,
            max_upload_size=MAX_FILE_SIZE_MB,
        )
        if upload is None:
            st.info("Upload a dataset to get started.")
        dataset = _get_dataset(upload)
    else:
        st.caption("Explore ChurnIQ with a built-in synthetic customer dataset.")
        dataset = _get_dataset(None, demo=True)

    if dataset is None:
        return

    df, report, dataset_key = dataset["df"], dataset["report"], dataset["key"]
    st.divider()

    # Dataset overview
    st.header("📊 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{report['total_rows']:,}"
    )

    col2.metric(
        "Total Columns",
        report["total_columns"]
    )

    col3.metric(
        "Missing Values",
        report["missing_values"]
    )

    col4.metric(
        "Duplicate Records",
        report["duplicate_rows"]
    )

    st.divider()

    # Dataset preview
    st.header("🔍 Dataset Preview")

    st.dataframe(
        df.head(50),
        hide_index=True,
        alt="Preview of up to 50 dataset records"
    )

    st.caption("Displaying up to the first 50 records.")

    st.divider()

    # Data quality report
    st.header("🛡️ Data Quality Report")

    st.dataframe(
        report["column_report"],
        hide_index=True,
        alt="Data type, missing values, and unique values for each column"
    )

    if report["missing_values"] > 0:

        st.warning(
            f"Found {report['missing_values']} missing values "
            f"({report['missing_percentage']}% of all cells)."
        )

    if report["duplicate_rows"] > 0:

        st.warning(
            f"Found {report['duplicate_rows']} duplicate records."
        )

    if (
        report["missing_values"] == 0
        and report["duplicate_rows"] == 0
    ):

        st.success(
            "No missing values or duplicate records detected."
        )

    st.divider()

    # Column classification
    st.header("📋 Column Classification")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Numerical Columns")

        for column in report["numeric_columns"]:
            st.write(f"• {column}")

    with col2:

        st.subheader("Categorical Columns")

        for column in report["categorical_columns"]:
            st.write(f"• {column}")

    st.divider()

    mapping = render_column_mapping(
        df, dataset_key, dataset["unique_counts"], synthetic=dataset_key == "synthetic_demo",
    )
    if mapping is None:
        dataset.pop("analysis", None)
        dataset.pop("analysis_signature", None)
        _clear_model_state()
        return

    try:
        analytics, prepared, error = _get_analysis(dataset, mapping)
    except Exception:
        st.error("The selected data could not be analyzed. Review the column mapping.")
        return

    render_preprocessing(mapping, prepared, error)
    render_analytics(analytics, dataset_key)

    if prepared is not None:
        render_model_dashboard(prepared, dataset_key)
