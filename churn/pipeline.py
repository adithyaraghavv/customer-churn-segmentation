"""Run the whole analysis once and return every result in a single dict."""
from __future__ import annotations

import pandas as pd

from . import business, model, segmentation, sql_analysis


def run_analysis(df: pd.DataFrame, seed: int = 42,
                 assumptions: business.Assumptions = business.Assumptions()) -> dict:
    X_train, X_test, y_train, y_test = model.split(df, seed)
    cv = model.compare_models(X_train, y_train, seed)
    fit = model.fit_and_evaluate(X_train, X_test, y_train, y_test, cv, seed)
    importance = model.feature_importance(fit["model"], X_test, y_test, seed)

    segmented, seg_summary, seg_diag = segmentation.segment_customers(df, seed)

    test = df.loc[X_test.index, ["customerID", "MonthlyCharges", "Contract"]].copy()
    test["churn"] = y_test.values
    test["churn_probability"] = fit["proba"]
    curve = business.targeting_curve(test["churn"], test["churn_probability"],
                                     test["MonthlyCharges"], assumptions)
    return {
        "n_customers": int(len(df)),
        "churn_rate": float(df["churn"].mean()),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cv_results": cv,
        "best_model": fit["best_model"],
        "threshold": fit["threshold"],
        "test_metrics": fit["test"],
        "baseline_test_metrics": fit["baseline_test"],
        "feature_importance": importance,
        "segments": seg_summary,
        "segmentation": seg_diag,
        "segmented_customers": segmented,
        "sql": sql_analysis.run_queries(df),
        "assumptions": assumptions.__dict__.copy(),
        "business_curve": curve,
        "business_summary": business.summarize(curve),
        "scored_test_customers": test,
    }


def to_jsonable(results: dict) -> dict:
    """Drop the big tables and keep the numbers that go in results/metrics.json."""
    keep = ["n_customers", "churn_rate", "n_train", "n_test", "cv_results", "best_model",
            "threshold", "test_metrics", "baseline_test_metrics", "feature_importance",
            "segmentation", "assumptions", "business_summary"]
    out = {k: results[k] for k in keep}
    out["segmentation"] = {**results["segmentation"],
                           "silhouette_by_k": {str(k): v for k, v in
                                               results["segmentation"]["silhouette_by_k"].items()}}
    out["segments"] = results["segments"].to_dict(orient="records")
    out["sql"] = {k: v.to_dict(orient="records") for k, v in results["sql"].items()}
    return out
