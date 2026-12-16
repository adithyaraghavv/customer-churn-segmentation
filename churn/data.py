"""Load, download and clean the Telco customer churn dataset.

The dataset is a public sample published by IBM (one row per telecom customer).
It is downloaded on first use into ``data/`` (which git ignores).
"""
from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATA_PATH = Path("data") / "telco_churn.csv"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = set(FEATURES) | {"customerID", "Churn"}


class DataError(Exception):
    """The dataset is missing, cannot be downloaded, or has the wrong shape."""


def download(path: Path = DATA_PATH, url: str = DATA_URL, timeout: int = 30) -> Path:
    """Download the CSV to ``path`` and check it looks right before keeping it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
            tmp.write_bytes(resp.read())
        missing = REQUIRED_COLUMNS - set(pd.read_csv(tmp, nrows=5).columns)
        if missing:
            raise DataError(f"Downloaded file is missing columns: {sorted(missing)}")
    except (urllib.error.URLError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        raise DataError(
            f"Could not download the dataset ({exc}).\n"
            f"Download it manually from {url}\n"
            f"and save it as {path}."
        ) from exc
    except DataError:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)
    return path


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy with a numeric ``churn`` column (1 = left, 0 = stayed)."""
    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise DataError(f"Dataset is missing columns: {sorted(missing)}")
    df = raw.copy()
    total = df["TotalCharges"].astype(str).str.strip().replace("", np.nan)
    df["TotalCharges"] = pd.to_numeric(total, errors="coerce")
    # Blank TotalCharges only occurs for brand-new customers (tenure 0): nothing
    # has been billed yet, so the true value is 0 rather than "unknown".
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    df = df.dropna(subset=["TotalCharges"])
    df["churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    if df["churn"].isna().any():
        raise DataError("Column 'Churn' must contain only 'Yes' or 'No'.")
    df["churn"] = df["churn"].astype(int)
    return df.drop(columns="Churn").reset_index(drop=True)


def load_data(path: Path = DATA_PATH, download_if_missing: bool = True) -> pd.DataFrame:
    """Read and clean the dataset, downloading it first if needed."""
    path = Path(path)
    if not path.exists():
        if not download_if_missing:
            raise DataError(f"{path} not found. Run `python -m churn` to download it.")
        download(path)
    return clean(pd.read_csv(path))
