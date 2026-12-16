"""Churn prediction: compare models fairly and evaluate on held-out customers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES

MODELS = {
    # Always predicts the majority class. Anything useful must beat this.
    "majority_baseline": lambda seed: DummyClassifier(strategy="prior"),
    "logistic_regression": lambda seed: LogisticRegression(max_iter=1000),
    "random_forest": lambda seed: RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=1),
}


def build_pipeline(name: str, seed: int = 42) -> Pipeline:
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODELS)}")
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("prep", prep), ("model", MODELS[name](seed))])


def split(df: pd.DataFrame, seed: int = 42, test_size: float = 0.2):
    """Stratified train/test split so both parts keep the same churn rate."""
    return train_test_split(df[FEATURES], df["churn"], test_size=test_size,
                            stratify=df["churn"], random_state=seed)


def metrics_at(y_true, proba, threshold: float) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
    }


def best_f1_threshold(y_true, proba) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def compare_models(X_train, y_train, seed: int = 42, folds: int = 5) -> dict:
    """5-fold cross-validation on the TRAINING data only (test data stays untouched)."""
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    out = {}
    for name in MODELS:
        res = cross_validate(build_pipeline(name, seed), X_train, y_train, cv=cv,
                             scoring=["roc_auc", "average_precision"])
        out[name] = {
            "cv_roc_auc_mean": float(res["test_roc_auc"].mean()),
            "cv_roc_auc_std": float(res["test_roc_auc"].std()),
            "cv_pr_auc_mean": float(res["test_average_precision"].mean()),
        }
    return out


def fit_and_evaluate(X_train, X_test, y_train, y_test, cv_results: dict, seed: int = 42):
    """Pick the best model by cross-validation, tune the threshold on training
    data, then report held-out test metrics once."""
    real = {k: v for k, v in cv_results.items() if k != "majority_baseline"}
    best = max(real, key=lambda k: real[k]["cv_roc_auc_mean"])
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = cross_val_predict(build_pipeline(best, seed), X_train, y_train, cv=cv,
                            method="predict_proba")[:, 1]
    threshold = best_f1_threshold(y_train, oof)
    model = build_pipeline(best, seed).fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    baseline = build_pipeline("majority_baseline", seed).fit(X_train, y_train)
    base_proba = baseline.predict_proba(X_test)[:, 1]
    return {
        "best_model": best,
        "model": model,
        "proba": proba,
        "threshold": threshold,
        "test": metrics_at(y_test, proba, threshold),
        "baseline_test": metrics_at(y_test, base_proba, 0.5),
    }


def feature_importance(model, X_test, y_test, seed: int = 42, top: int = 8) -> list[dict]:
    """Permutation importance: how much does ROC-AUC drop when a column is shuffled?"""
    res = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                                 n_repeats=5, random_state=seed, n_jobs=1)
    order = np.argsort(res.importances_mean)[::-1][:top]
    return [{"feature": FEATURES[i], "auc_drop": float(res.importances_mean[i])} for i in order]
