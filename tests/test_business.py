import pandas as pd
import pytest

from churn import business as b


def test_curve_matches_hand_calculation():
    a = b.Assumptions(offer_cost=10, save_rate=0.5, horizon_months=2)
    # ranked by probability: customer B (churns, $100), A (stays, $50), C (churns, $20)
    curve = b.targeting_curve([0, 1, 1], [0.5, 0.9, 0.1], [50, 100, 20], a)
    # B: 0.5*100*2 - 10 = 90 ; A: -10 ; C: 0.5*20*2 - 10 = 10
    assert curve["cumulative_net"].tolist() == [90, 80, 90]
    assert curve["contacted"].tolist() == [1, 2, 3]


def test_summary_picks_best_stopping_point():
    curve = pd.DataFrame({"contacted": [1, 2, 3], "pct_contacted": [1/3, 2/3, 1],
                          "cumulative_net": [90.0, 80.0, 70.0]})
    s = b.summarize(curve)
    assert s["contact"] == 1 and s["net_value"] == 90.0
    assert s["net_if_contact_everyone"] == 70.0


def test_summary_says_contact_nobody_when_offers_never_pay_off():
    curve = pd.DataFrame({"contacted": [1, 2], "pct_contacted": [.5, 1],
                          "cumulative_net": [-5.0, -9.0]})
    assert b.summarize(curve)["contact"] == 0


@pytest.mark.parametrize("kwargs", [{"offer_cost": -1}, {"save_rate": 1.5}, {"horizon_months": 0}])
def test_bad_assumptions_are_rejected(kwargs):
    with pytest.raises(ValueError):
        b.Assumptions(**kwargs)
