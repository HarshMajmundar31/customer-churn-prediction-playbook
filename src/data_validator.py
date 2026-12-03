
import pandas as pd


def validate_dataset(df):
    """
    Generate a data quality report for an uploaded dataset.
    """

    total_rows = len(df)
    total_columns = len(df.columns)

    missing_values = int(df.isnull().sum().sum())

    duplicate_rows = int(df.duplicated().sum())

    total_cells = total_rows * total_columns

    missing_percentage = (
        missing_values / total_cells * 100
        if total_cells > 0
        else 0
    )

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    # Column-level data quality report
    column_report = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Missing (%)": (
            df.isnull().mean() * 100
        ).round(2).values,
        "Unique Values": df.nunique().values
    })

    report = {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "missing_values": missing_values,
        "missing_percentage": round(missing_percentage, 2),
        "duplicate_rows": duplicate_rows,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "column_report": column_report
    }

    return report
