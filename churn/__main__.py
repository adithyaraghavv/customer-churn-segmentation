"""Command line: ``python -m churn`` runs everything and writes results/ and docs/."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import data, pipeline, report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m churn", description=__doc__)
    p.add_argument("--data", type=Path, default=data.DATA_PATH, help="path to the Telco CSV")
    p.add_argument("--out", type=Path, default=Path("."), help="folder to write results/ and docs/")
    p.add_argument("--no-download", action="store_true", help="fail instead of downloading the CSV")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    try:
        df = data.load_data(args.data, download_if_missing=not args.no_download)
    except data.DataError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    res = pipeline.run_analysis(df, seed=args.seed)
    results_dir = args.out / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(
        json.dumps(pipeline.to_jsonable(res), indent=2), encoding="utf-8")
    res["segments"].to_csv(results_dir / "segments.csv", index=False)
    report.make_dashboard(res, args.out / "docs" / "dashboard.png")
    m, b = res["test_metrics"], res["baseline_test_metrics"]
    print(f"Customers: {res['n_customers']:,}  churn rate: {res['churn_rate']:.1%}")
    print(f"Best model: {res['best_model']}  (threshold {res['threshold']:.2f})")
    print(f"Held-out test: ROC-AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f}  "
          f"precision {m['precision']:.2f}  recall {m['recall']:.2f}")
    print(f"Majority baseline: accuracy {b['accuracy']:.3f}  ROC-AUC {b['roc_auc']:.3f}")
    print(f"Wrote {results_dir}/metrics.json, segments.csv and docs/dashboard.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
