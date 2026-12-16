"""Business questions answered with real SQL (in-memory SQLite, standard library)."""
from __future__ import annotations

import sqlite3

import pandas as pd

QUERIES = {
    "churn_by_contract": """
        SELECT Contract,
               COUNT(*)                          AS customers,
               ROUND(100.0 * AVG(churn), 1)      AS churn_pct,
               ROUND(AVG(MonthlyCharges), 2)     AS avg_monthly_charges
        FROM customers
        GROUP BY Contract
        ORDER BY churn_pct DESC""",
    "churn_by_tenure_band": """
        SELECT CASE WHEN tenure < 12 THEN '0-11 months'
                    WHEN tenure < 24 THEN '12-23 months'
                    WHEN tenure < 48 THEN '24-47 months'
                    ELSE '48+ months' END        AS tenure_band,
               COUNT(*)                          AS customers,
               ROUND(100.0 * AVG(churn), 1)      AS churn_pct
        FROM customers
        GROUP BY tenure_band
        ORDER BY MIN(tenure)""",
    "high_value_at_risk": """
        SELECT COUNT(*)                          AS customers,
               ROUND(100.0 * AVG(churn), 1)      AS churn_pct,
               ROUND(SUM(CASE WHEN churn = 1 THEN MonthlyCharges ELSE 0 END), 2)
                                                 AS monthly_revenue_lost
        FROM customers
        WHERE MonthlyCharges > 80 AND Contract = 'Month-to-month'""",
    "churned_vs_stayed": """
        SELECT CASE churn WHEN 1 THEN 'churned' ELSE 'stayed' END AS status,
               COUNT(*)                          AS customers,
               ROUND(AVG(MonthlyCharges), 2)     AS avg_monthly_charges,
               ROUND(AVG(tenure), 1)             AS avg_tenure_months
        FROM customers
        GROUP BY churn""",
}


def run_queries(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    with sqlite3.connect(":memory:") as con:
        df.to_sql("customers", con, index=False)
        return {name: pd.read_sql_query(sql, con) for name, sql in QUERIES.items()}
