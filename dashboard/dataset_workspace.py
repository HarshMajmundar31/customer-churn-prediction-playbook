from dashboard.analytics_dashboard import render_analytics
from dashboard.preprocessing import render_preprocessing
import hashlib

from dashboard.column_mapping import render_column_mapping
import streamlit as st

from src.data_loader import load_dataset
from src.data_validator import validate_dataset


def render_dataset_workspace():

    st.title("📂 Dataset Workspace")

    st.write(
        "Upload your customer dataset to begin "
        "your churn intelligence analysis."
    )

    st.warning(
        "Development preview: upload only synthetic "
        "or non-confidential customer data."
    )

    st.divider()

    # Dataset upload
    uploaded_file = st.file_uploader(
        "Upload Customer Dataset",
        type=["csv", "xlsx"],
        help="Supported formats: CSV and XLSX. Maximum 20 MB."
    )

    if uploaded_file is None:

        st.info("Upload a dataset to get started.")

        return

    try:

        with st.spinner("Processing your dataset..."):

            df = load_dataset(uploaded_file)

            report = validate_dataset(df)

    except ValueError as error:

        st.error(str(error))

        return

    except Exception:

        st.error(
            "Unable to read this dataset. "
            "Please check the file format and contents."
        )

        return

    st.success("Dataset uploaded successfully!")

    st.caption(f"File name: {uploaded_file.name}")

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
        use_container_width=True,
        hide_index=True
    )

    st.caption("Displaying up to the first 50 records.")

    st.divider()

    # Data quality report
    st.header("🛡️ Data Quality Report")

    st.dataframe(
        report["column_report"],
        use_container_width=True,
        hide_index=True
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

        # Identify the uploaded dataset
    dataset_key = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()

    # Render column mapping
    mapping = render_column_mapping(
        df,
        dataset_key
    )
    if mapping is not None:

        prepared = render_preprocessing(
            df,
            mapping
        )

        # Display analytics in both operating modes
        render_analytics(
            df,
            mapping,
            dataset_key
        )

        if prepared is not None:

            st.info(
                "Next stage: Automated Machine Learning "
                "and Model Evaluation."
            )
    
