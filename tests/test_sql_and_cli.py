import json

from churn import __main__ as cli
from churn import sql_analysis


def test_sql_counts_match_pandas(clean_df):
    res = sql_analysis.run_queries(clean_df)
    by_contract = res["churn_by_contract"]
    assert by_contract["customers"].sum() == len(clean_df)
    expected = clean_df[(clean_df.MonthlyCharges > 80) & (clean_df.Contract == "Month-to-month")]
    assert res["high_value_at_risk"]["customers"].iloc[0] == len(expected)
    assert res["churned_vs_stayed"]["customers"].sum() == len(clean_df)


def test_cli_writes_all_outputs(tmp_path, raw_df, capsys):
    csv = tmp_path / "t.csv"
    raw_df.to_csv(csv, index=False)
    code = cli.main(["--data", str(csv), "--out", str(tmp_path / "out"), "--no-download"])
    assert code == 0
    metrics = json.loads((tmp_path / "out/results/metrics.json").read_text())
    assert metrics["n_customers"] == len(raw_df)
    assert (tmp_path / "out/results/segments.csv").exists()
    assert (tmp_path / "out/docs/dashboard.png").stat().st_size > 10_000
    assert "ROC-AUC" in capsys.readouterr().out


def test_cli_reports_missing_data_without_traceback(tmp_path, capsys):
    code = cli.main(["--data", str(tmp_path / "nope.csv"), "--no-download", "--out", str(tmp_path)])
    assert code == 1
    assert "not found" in capsys.readouterr().err
