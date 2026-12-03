
import pandas as pd
from pathlib import Path


MAX_FILE_SIZE_MB = 20


def load_dataset(uploaded_file):
    """
    Load a customer dataset from a CSV or XLSX file.
    """

    if uploaded_file is None:
        raise ValueError("No dataset has been uploaded.")

    # Validate file size
    file_size_mb = uploaded_file.size / (1024 * 1024)

    if file_size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(
            f"File size exceeds the "
            f"{MAX_FILE_SIZE_MB} MB limit."
        )

    # Identify file extension
    extension = Path(uploaded_file.name).suffix.lower()

    uploaded_file.seek(0)

    # Load dataset
    if extension == ".csv":
        try:
            df = pd.read_csv(uploaded_file)

        except UnicodeDecodeError:
            uploaded_file.seek(0)

            df = pd.read_csv(
                uploaded_file,
                encoding="cp1252"
            )

    elif extension == ".xlsx":
        df = pd.read_excel(
            uploaded_file,
            engine="openpyxl"
        )

    else:
        raise ValueError(
            "Unsupported file format. "
            "Please upload a CSV or XLSX file."
        )

    # Validate dataset contents
    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    # Clean column names
    df.columns = df.columns.astype(str).str.strip()

    if df.columns.duplicated().any():
        raise ValueError(
            "The dataset contains duplicate column names."
        )

    return df
