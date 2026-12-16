"""Draw the results dashboard from real analysis output."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def make_dashboard(results: dict, path: Path) -> Path:
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle("Telco customer churn: results from the real dataset "
                 f"({results['n_customers']:,} customers)", fontsize=15, fontweight="bold")

    by_contract = results["sql"]["churn_by_contract"]
    ax[0, 0].bar(by_contract["Contract"], by_contract["churn_pct"], color="#e74c3c")
    ax[0, 0].set_title("Churn rate by contract type (SQL)")
    ax[0, 0].set_ylabel("% churned")

    names = list(results["cv_results"])
    auc = [results["cv_results"][n]["cv_roc_auc_mean"] for n in names]
    err = [results["cv_results"][n]["cv_roc_auc_std"] for n in names]
    ax[0, 1].bar([n.replace("_", "\n") for n in names], auc, yerr=err, color="#3498db", capsize=4)
    ax[0, 1].axhline(0.5, color="grey", ls="--", lw=1)
    ax[0, 1].set_ylim(0.4, 1.0)
    ax[0, 1].set_title("Model comparison (5-fold CV ROC-AUC, train data)")

    seg = results["segments"]
    ax[0, 2].barh(seg["segment"], seg["churn_rate"] * 100, color="#f39c12")
    ax[0, 2].set_title("Churn rate by customer segment")
    ax[0, 2].set_xlabel("% churned")
    ax[0, 2].invert_yaxis()

    imp = results["feature_importance"][::-1]
    ax[1, 0].barh([i["feature"] for i in imp], [i["auc_drop"] for i in imp], color="#2ecc71")
    ax[1, 0].set_title("Top drivers (ROC-AUC drop when shuffled)")

    ks = sorted(results["segmentation"]["silhouette_by_k"])
    ax[1, 1].plot(ks, [results["segmentation"]["silhouette_by_k"][k] for k in ks], "o-", color="#9b59b6")
    ax[1, 1].axvline(results["segmentation"]["k"], color="grey", ls="--", lw=1)
    ax[1, 1].set_title("Silhouette score by number of segments")
    ax[1, 1].set_xlabel("k (dashed = chosen)")

    curve = results["business_curve"]
    ax[1, 2].plot(curve["pct_contacted"] * 100, curve["cumulative_net"], color="#1abc9c")
    ax[1, 2].axhline(0, color="grey", lw=1)
    ax[1, 2].set_title("Net value of contacting top-risk customers\n(uses ASSUMED costs)")
    ax[1, 2].set_xlabel("% of customers contacted")
    ax[1, 2].set_ylabel("net value ($)")

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path
