"""Customer segmentation with KMeans.

Churn is NOT used to build the segments, so the churn rate of each segment is an
honest, independent description of it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

SERVICE_COLUMNS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies"]
SEGMENT_FEATURES = ["tenure", "MonthlyCharges", "n_services"]


def add_n_services(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["n_services"] = (out[SERVICE_COLUMNS] == "Yes").sum(axis=1)
    return out


def choose_k(X: np.ndarray, k_min: int = 3, k_max: int = 6, seed: int = 42):
    """Silhouette score for k = 2..8; pick the best k inside [k_min, k_max].

    The range is a business choice: fewer than 3 groups is too coarse to act on,
    more than 6 is too many campaigns to run.
    """
    scores = {}
    for k in range(2, 9):
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
        scores[k] = float(silhouette_score(X, labels, sample_size=min(4000, len(X)),
                                           random_state=seed))
    best = max(range(k_min, k_max + 1), key=lambda k: scores[k])
    return best, scores


def stability(X: np.ndarray, base_labels: np.ndarray, k: int, seed: int = 42,
              rounds: int = 10) -> float:
    """Mean adjusted Rand index between the base clustering and clusterings fit on
    bootstrap resamples. Near 1.0 means the segments are reproducible."""
    rng = np.random.default_rng(seed)
    aris = []
    for _ in range(rounds):
        idx = rng.choice(len(X), len(X), replace=True)
        km = KMeans(n_clusters=k, n_init=5, random_state=int(rng.integers(1_000_000))).fit(X[idx])
        aris.append(adjusted_rand_score(base_labels, km.predict(X)))
    return float(np.mean(aris))


def name_segments(summary: pd.DataFrame, overall: pd.Series) -> dict[int, str]:
    """Give every cluster a unique, data-derived name (never a hard-coded guess)."""
    names = {}
    for cid, row in summary.iterrows():
        tenure = "Long tenure" if row["tenure"] >= overall["tenure"] else "Short tenure"
        spend = "high spend" if row["MonthlyCharges"] >= overall["MonthlyCharges"] else "low spend"
        names[cid] = f"{tenure}, {spend}"
    for dup in {n for n in names.values() if list(names.values()).count(n) > 1}:
        for cid in [c for c, n in names.items() if n == dup]:
            extras = "many add-ons" if summary.loc[cid, "n_services"] >= overall["n_services"] else "few add-ons"
            names[cid] = f"{dup}, {extras}"
    for dup in {n for n in names.values() if list(names.values()).count(n) > 1}:
        for cid in [c for c, n in names.items() if n == dup]:
            names[cid] = f"{dup} (#{cid})"
    return names


def segment_customers(df: pd.DataFrame, seed: int = 42, k_min: int = 3, k_max: int = 6):
    """Return (df with segment columns, summary table, diagnostics)."""
    df = add_n_services(df)
    X = StandardScaler().fit_transform(df[SEGMENT_FEATURES])
    k, silhouettes = choose_k(X, k_min, k_max, seed)
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
    out = df.copy()
    out["segment_id"] = labels
    summary = out.groupby("segment_id").agg(
        customers=("customerID", "count"),
        tenure=("tenure", "mean"),
        MonthlyCharges=("MonthlyCharges", "mean"),
        n_services=("n_services", "mean"),
        churn_rate=("churn", "mean"),
    )
    names = name_segments(summary, out[SEGMENT_FEATURES].mean())
    out["segment"] = out["segment_id"].map(names)
    summary.insert(0, "segment", summary.index.map(names))
    summary["share"] = summary["customers"] / len(out)
    summary = summary.sort_values("churn_rate", ascending=False).round(3)
    diag = {"k": int(k), "silhouette_by_k": silhouettes,
            "bootstrap_stability_ari": stability(X, labels, k, seed)}
    return out, summary.reset_index(drop=True), diag
