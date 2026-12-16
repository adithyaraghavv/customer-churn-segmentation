import numpy as np
import pandas as pd
import pytest

from churn import data


def make_raw(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Small Telco-shaped dataset with a real (noisy) signal and no network needed."""
    rng = np.random.default_rng(seed)
    yn = lambda p=0.5: np.where(rng.random(n) < p, "Yes", "No")  # noqa: E731
    tenure = rng.integers(0, 72, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    monthly = rng.uniform(20, 110, n).round(2)
    logit = -0.05 * tenure + 1.6 * (contract == "Month-to-month") - 1.0
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))
    total = (tenure * monthly).round(2).astype(str)
    total[tenure == 0] = " "  # the real dataset has blanks for brand-new customers
    return pd.DataFrame({
        "customerID": [f"C{i:05d}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.integers(0, 2, n),
        "Partner": yn(), "Dependents": yn(),
        "tenure": tenure,
        "PhoneService": yn(0.9),
        "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": yn(), "OnlineBackup": yn(), "DeviceProtection": yn(),
        "TechSupport": yn(), "StreamingTV": yn(), "StreamingMovies": yn(),
        "Contract": contract,
        "PaperlessBilling": yn(),
        "PaymentMethod": rng.choice(["Electronic check", "Mailed check", "Credit card"], n),
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "Churn": np.where(churn, "Yes", "No"),
    })


@pytest.fixture
def raw_df():
    return make_raw()


@pytest.fixture
def clean_df(raw_df):
    return data.clean(raw_df)
