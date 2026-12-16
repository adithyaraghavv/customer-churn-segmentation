import numpy as np
import pytest

from churn import model


def test_split_keeps_churn_rate_and_has_no_overlap(clean_df):
    X_tr, X_te, y_tr, y_te = model.split(clean_df)
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.02
    assert len(X_te) == pytest.approx(0.2 * len(clean_df), abs=2)


def test_features_exclude_target_and_id(clean_df):
    X_tr, *_ = model.split(clean_df)
    assert "churn" not in X_tr.columns and "customerID" not in X_tr.columns


def test_metrics_for_perfect_and_useless_scores():
    y = np.array([0, 0, 1, 1])
    perfect = model.metrics_at(y, np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert perfect["roc_auc"] == 1.0 and perfect["recall"] == 1.0 and perfect["precision"] == 1.0
    assert model.metrics_at(y, np.full(4, 0.5), 0.5)["roc_auc"] == 0.5


def test_best_threshold_is_inside_grid():
    y = np.array([0, 0, 0, 1, 1, 1])
    t = model.best_f1_threshold(y, np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9]))
    assert 0.3 <= t <= 0.6


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError, match="Unknown model"):
        model.build_pipeline("magic")


def test_model_beats_majority_baseline_on_data_with_signal(clean_df):
    X_tr, X_te, y_tr, y_te = model.split(clean_df)
    cv = model.compare_models(X_tr, y_tr, folds=3)
    assert cv["majority_baseline"]["cv_roc_auc_mean"] == pytest.approx(0.5)
    fit = model.fit_and_evaluate(X_tr, X_te, y_tr, y_te, cv)
    assert fit["test"]["roc_auc"] > 0.65
    assert fit["best_model"] != "majority_baseline"
    assert fit["baseline_test"]["recall"] == 0.0


def test_unseen_category_at_prediction_time_does_not_crash(clean_df):
    X_tr, X_te, y_tr, _ = model.split(clean_df)
    pipe = model.build_pipeline("logistic_regression").fit(X_tr, y_tr)
    X_new = X_te.head(3).copy()
    X_new["PaymentMethod"] = "Bitcoin"
    assert pipe.predict_proba(X_new).shape == (3, 2)
