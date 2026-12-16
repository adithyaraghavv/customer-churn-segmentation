import pandas as pd

from churn import segmentation as seg


def test_every_customer_gets_exactly_one_named_segment(clean_df):
    out, summary, diag = seg.segment_customers(clean_df)
    assert out["segment"].notna().all()
    assert summary["customers"].sum() == len(clean_df)
    assert summary["segment"].is_unique
    assert 3 <= diag["k"] <= 6


def test_segments_do_not_depend_on_churn(clean_df):
    a, *_ = seg.segment_customers(clean_df)
    flipped = clean_df.assign(churn=1 - clean_df["churn"])
    b, *_ = seg.segment_customers(flipped)
    assert (a["segment_id"].values == b["segment_id"].values).all()


def test_same_seed_gives_same_segments(clean_df):
    a, *_ = seg.segment_customers(clean_df, seed=7)
    b, *_ = seg.segment_customers(clean_df, seed=7)
    assert (a["segment_id"].values == b["segment_id"].values).all()


def test_duplicate_profile_names_are_made_unique():
    summary = pd.DataFrame({"tenure": [50, 55, 5], "MonthlyCharges": [90, 95, 20],
                            "n_services": [4, 1, 0]})
    overall = pd.Series({"tenure": 30, "MonthlyCharges": 60, "n_services": 2})
    names = seg.name_segments(summary, overall)
    assert len(set(names.values())) == 3
    assert "many add-ons" in names[0] and "few add-ons" in names[1]


def test_n_services_counts_yes_answers(clean_df):
    out = seg.add_n_services(clean_df)
    assert out["n_services"].between(0, len(seg.SERVICE_COLUMNS)).all()
