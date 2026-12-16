"""Streamlit app: explore churn risk, segments and the retention business case.

Run with:  streamlit run app.py
"""
import tempfile
from pathlib import Path

import streamlit as st

from churn import business, data, pipeline, report

st.set_page_config(page_title="Customer churn & segmentation", layout="wide")
st.title("Customer segmentation & churn prediction")
st.caption("Public IBM Telco dataset (7,043 customers). Business numbers use the "
           "assumptions you set in the sidebar; they are not real campaign results.")


@st.cache_data(show_spinner="Loading data (downloads on first run)...")
def load():
    return data.load_data()


@st.cache_data(show_spinner="Training models (about 15 seconds)...")
def analyse(df):
    return pipeline.run_analysis(df)


try:
    df = load()
except data.DataError as exc:
    st.error(str(exc))
    st.stop()

res = analyse(df)
test = res["scored_test_customers"]

st.sidebar.header("Business assumptions")
offer_cost = st.sidebar.slider("Cost of one retention offer ($)", 0, 200, 20)
save_rate = st.sidebar.slider("Share of would-be churners the offer keeps", 0.0, 1.0, 0.30, 0.05)
horizon = st.sidebar.slider("Months of revenue a saved customer is worth", 1, 36, 12)
a = business.Assumptions(offer_cost, save_rate, horizon)
curve = business.targeting_curve(test["churn"], test["churn_probability"], test["MonthlyCharges"], a)
best = business.summarize(curve)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Model", "Segments", "At-risk customers", "Business case", "Full dashboard"])

with tab1:
    m, b = res["test_metrics"], res["baseline_test_metrics"]
    c = st.columns(4)
    c[0].metric("ROC-AUC (held-out)", f"{m['roc_auc']:.3f}", help="0.5 = random guessing")
    c[1].metric("PR-AUC", f"{m['pr_auc']:.3f}", help=f"Always-'stay' baseline: {b['pr_auc']:.3f}")
    c[2].metric("Precision", f"{m['precision']:.2f}")
    c[3].metric("Recall", f"{m['recall']:.2f}")
    st.write(f"Best model by cross-validation: **{res['best_model'].replace('_', ' ')}**, "
             f"threshold {res['threshold']:.2f}, evaluated on {res['n_test']:,} customers "
             "the model never saw while training.")
    st.dataframe({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in res["cv_results"].items()})
    st.subheader("What drives churn")
    st.bar_chart({i["feature"]: i["auc_drop"] for i in res["feature_importance"]})

with tab2:
    seg = res["segmentation"]
    st.write(f"{seg['k']} segments (KMeans on tenure, monthly charges, add-on services). "
             f"Bootstrap stability (ARI): {seg['bootstrap_stability_ari']:.2f}.")
    st.dataframe(res["segments"], hide_index=True)
    st.subheader("Churn by contract type (SQL)")
    st.dataframe(res["sql"]["churn_by_contract"], hide_index=True)

with tab3:
    n = st.slider("Show top N customers by churn risk", 10, 200, 50, 10)
    top = test.sort_values("churn_probability", ascending=False).head(n)
    st.dataframe(top[["customerID", "Contract", "MonthlyCharges", "churn_probability"]],
                 hide_index=True)
    st.download_button("Download as CSV", top.to_csv(index=False), "at_risk_customers.csv")

with tab4:
    if best["contact"] == 0:
        st.warning("With these assumptions no retention offer pays for itself.")
    else:
        st.success(f"Best plan: contact the {best['contact']:,} highest-risk customers "
                   f"({best['pct_contacted']:.0%}) for a net value of ${best['net_value']:,.0f}.")
        st.write(f"Contacting everyone would net ${best['net_if_contact_everyone']:,.0f}; "
                 f"contacting the same number at random ${best['net_if_random_same_count']:,.0f}.")
    st.line_chart(curve.set_index("pct_contacted")["cumulative_net"])

with tab5:
    st.caption("Everything in one picture, plus the SQL results behind it.")
    with tempfile.TemporaryDirectory() as tmp:
        st.image(str(report.make_dashboard(res, Path(tmp) / "dashboard.png")))
    for name, table in res["sql"].items():
        st.subheader(name.replace("_", " ").capitalize())
        st.dataframe(table, hide_index=True)
