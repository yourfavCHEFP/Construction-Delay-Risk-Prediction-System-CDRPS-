"""
Ingestion Module — file_loader.py

Responsibilities:
- Validate file extensions (.csv, .xlsx, .xls)
- Load CSV or Excel files safely
- Handle encoding issues gracefully
- Provide a clean preview of the dataset (returned, not printed)
- Never expose raw stack traces to the user
"""

import os
import pandas as pd


# 1. validate_file_extension(path: str)
def validate_file_extension(path: str):
    """Validate that the file has a supported extension."""
    allowed_extensions = (".csv", ".xlsx", ".xls")
    if not path.lower().endswith(allowed_extensions):
        raise ValueError(
            "Unsupported file format. Please upload a CSV or Excel file (.csv, .xlsx, .xls)."
        )


# 2. load_file(path: str) -> pd.DataFrame
def load_file(path: str) -> pd.DataFrame:
    """
    Load a CSV or Excel dataset after validating the file extension.
    Handles encoding issues and empty files gracefully.
    """
    # Check file extension
    validate_file_extension(path)

    # Check file existence
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found at path: {path}")

    # Load CSV
    if path.lower().endswith(".csv"):
        try:
            df = pd.read_csv(path)
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin1")

    # Load Excel
    else:
        df = pd.read_excel(path)

    # Check for empty dataset
    if df.empty:
        raise ValueError("The uploaded file is empty. Please upload a file with data.")

    return df


# 3. preview_data(df: pd.DataFrame, n=5)
def preview_data(df: pd.DataFrame, n=5, num_rows=None):
    """
    Return the first n rows of the DataFrame.
    (No printing — the notebook decides how to display it.)
    """
    if num_rows is not None:
        n = num_rows

    return df.head(n)


# Upload limits enforced by the dashboard (bytes / rows / columns).
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
MAX_UPLOAD_ROWS = 5000
MAX_UPLOAD_COLUMNS = 500


# 4. validate_upload_bytes(file_bytes: bytes, file_name: str) -> None
def validate_upload_bytes(file_bytes: bytes, file_name: str) -> None:
    """Validate an uploaded file before parsing.

    Raises ValueError with an actionable message for:
    - empty files,
    - files larger than MAX_UPLOAD_BYTES,
    - unsupported extensions,
    - missing filename.
    """
    if not file_name:
        raise ValueError("The uploaded file has no name. Re-upload the file.")
    validate_file_extension(file_name)
    if not file_bytes:
        raise ValueError(
            "The uploaded file is empty (0 bytes). Export the survey data again "
            "and make sure it contains rows."
        )
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"The uploaded file is {len(file_bytes) / (1024 * 1024):.1f} MB, which "
            f"exceeds the {MAX_UPLOAD_BYTES / (1024 * 1024):.0f} MB limit. "
            "Split the file or remove unneeded columns and re-upload."
        )


# 5. load_upload_bytes(file_bytes: bytes, file_name: str, encoding=None) -> pd.DataFrame
def load_upload_bytes(file_bytes: bytes, file_name: str, encoding: str | None = None) -> pd.DataFrame:
    """Parse uploaded CSV/Excel bytes into a DataFrame with actionable errors.

    - Empty frames raise ValueError.
    - CSV decoding failures raise ValueError suggesting an encoding choice.
    - Malformed Excel files raise ValueError.
    """
    import io

    validate_upload_bytes(file_bytes, file_name)
    name = file_name.lower()
    if name.endswith(".csv"):
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding or "utf-8")
        except UnicodeDecodeError:
            if encoding:
                raise ValueError(
                    f"Could not decode the file as {encoding}. Try another encoding "
                    "(for example latin1 or cp1252)."
                ) from None
            try:
                df = pd.read_csv(io.BytesIO(file_bytes), encoding="latin1")
            except Exception as exc:
                raise ValueError(
                    "Could not decode the file. Pick an explicit encoding and re-upload."
                ) from exc
        except Exception as exc:
            raise ValueError(
                f"The CSV file could not be parsed ({exc}). Check that it is a "
                "well-formed CSV with a header row."
            ) from exc
    elif name.endswith((".xlsx", ".xls")):
        try:
            df = pd.read_excel(io.BytesIO(file_bytes))
        except Exception as exc:
            raise ValueError(
                f"The Excel file could not be read ({exc}). Make sure it is a valid "
                ".xlsx or .xls workbook."
            ) from exc
    else:
        raise ValueError("Unsupported file format. Please upload CSV or Excel files.")

    if df.empty:
        raise ValueError("The uploaded file contains no data rows.")
    if len(df.columns) != len(set(str(column) for column in df.columns)):
        raise ValueError(
            "The uploaded file contains duplicate column names. "
            "Rename duplicate headers and re-upload."
        )
    if df.shape[1] > MAX_UPLOAD_COLUMNS:
        raise ValueError(
            f"The file has {df.shape[1]} columns, above the {MAX_UPLOAD_COLUMNS}-column "
            "limit. Remove unneeded columns and re-upload."
        )
    return df
