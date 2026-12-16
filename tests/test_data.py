import urllib.error

import pandas as pd
import pytest

from churn import data


def test_blank_total_charges_for_new_customers_become_zero(raw_df):
    assert (raw_df["TotalCharges"].str.strip() == "").any()
    out = data.clean(raw_df)
    assert out["TotalCharges"].notna().all()
    assert (out.loc[out["tenure"] == 0, "TotalCharges"] == 0).all()


def test_churn_is_numeric_and_original_column_removed(raw_df):
    out = data.clean(raw_df)
    assert set(out["churn"].unique()) <= {0, 1}
    assert "Churn" not in out.columns


def test_missing_column_is_reported(raw_df):
    with pytest.raises(data.DataError, match="Contract"):
        data.clean(raw_df.drop(columns="Contract"))


def test_bad_churn_values_are_rejected(raw_df):
    raw_df.loc[0, "Churn"] = "Maybe"
    with pytest.raises(data.DataError, match="Churn"):
        data.clean(raw_df)


def test_unparseable_total_charges_row_is_dropped(raw_df):
    raw_df.loc[5, "tenure"] = 10
    raw_df.loc[5, "TotalCharges"] = "abc"
    assert len(data.clean(raw_df)) == len(raw_df) - 1


def test_download_failure_gives_helpful_error(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise urllib.error.URLError("no network")
    monkeypatch.setattr(data.urllib.request, "urlopen", boom)
    with pytest.raises(data.DataError, match="(?i)download it manually"):
        data.download(tmp_path / "x.csv")
    assert not list(tmp_path.iterdir())  # no half-written files left behind


def test_load_without_download_when_file_missing(tmp_path):
    with pytest.raises(data.DataError, match="not found"):
        data.load_data(tmp_path / "missing.csv", download_if_missing=False)


def test_load_reads_and_cleans_existing_file(tmp_path, raw_df):
    path = tmp_path / "t.csv"
    raw_df.to_csv(path, index=False)
    out = data.load_data(path, download_if_missing=False)
    assert len(out) == len(raw_df) and "churn" in out.columns
