"""Turn churn probabilities into a decision: who should we contact?

Every number here depends on the ASSUMPTIONS below. They are placeholders to be
replaced with the real cost of an offer and the real save rate of a campaign.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Assumptions:
    offer_cost: float = 20.0      # cost of contacting one customer with a retention offer ($)
    save_rate: float = 0.30       # share of would-be churners the offer keeps
    horizon_months: int = 12      # how many months of revenue a saved customer is worth

    def __post_init__(self):
        if self.offer_cost < 0:
            raise ValueError("offer_cost must be >= 0")
        if not 0 <= self.save_rate <= 1:
            raise ValueError("save_rate must be between 0 and 1")
        if self.horizon_months <= 0:
            raise ValueError("horizon_months must be > 0")


def targeting_curve(y_true, proba, monthly_charges, a: Assumptions = Assumptions()) -> pd.DataFrame:
    """Contact customers from highest to lowest churn probability and track the
    cumulative net value, using the customers' ACTUAL outcomes (test set).

    Contacting a customer who really would have churned earns
    save_rate * monthly_charges * horizon_months; every contact costs offer_cost.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(proba, dtype=float)
    charges = np.asarray(monthly_charges, dtype=float)
    order = np.argsort(-p, kind="stable")
    gain = y[order] * a.save_rate * charges[order] * a.horizon_months - a.offer_cost
    n = np.arange(1, len(y) + 1)
    return pd.DataFrame({
        "contacted": n,
        "pct_contacted": n / len(y),
        "cumulative_net": np.cumsum(gain),
    })


def summarize(curve: pd.DataFrame) -> dict:
    """Best stopping point versus contacting everyone or no one."""
    best_idx = int(curve["cumulative_net"].idxmax())
    best = curve.loc[best_idx]
    everyone = float(curve["cumulative_net"].iloc[-1])
    if best["cumulative_net"] <= 0:
        return {"contact": 0, "pct_contacted": 0.0, "net_value": 0.0,
                "net_if_contact_everyone": everyone}
    return {
        "contact": int(best["contacted"]),
        "pct_contacted": float(best["pct_contacted"]),
        "net_value": float(best["cumulative_net"]),
        "net_if_contact_everyone": everyone,
        # contacting the same number of customers at random earns this much
        "net_if_random_same_count": float(everyone * best["contacted"] / len(curve)),
    }
