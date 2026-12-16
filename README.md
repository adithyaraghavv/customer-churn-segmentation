# Customer Segmentation & Churn Prediction

Predict which telecom customers are likely to leave, group customers into segments, and
turn the predictions into a retention decision. Everything runs on a **real public dataset**
(IBM Telco, 7,043 customers) and costs nothing: no API keys, no paid services.

![Dashboard](docs/dashboard.png)

## Results (measured by running `python -m churn`)

| What | Result |
|---|---|
| Data | 7,043 customers, 26.5% churned |
| Evaluation | 80/20 stratified split. Models compared by 5-fold CV on the 80% training part only. Test set (1,409 customers) used once. |
| Best model | Logistic regression (CV ROC-AUC 0.846 vs random forest 0.845; always-"stay" baseline 0.500) |
| Held-out test | ROC-AUC **0.842**, PR-AUC 0.634 (baseline 0.265), precision 0.54, recall 0.72 at threshold 0.33 |
| Biggest churn drivers | tenure, internet service type, contract type, monthly charges |
| Segments | 4 (KMeans); churn ranges from 4.4% to 47.4% between segments; bootstrap stability (ARI) 0.94 |
| Contract effect (SQL) | month-to-month 42.7% churn, one-year 11.3%, two-year 2.8% |

Full numbers are in [`results/metrics.json`](results/metrics.json) and
[`results/segments.csv`](results/segments.csv). Re-running gives the same numbers (fixed seed).

**Honest notes**
- A simple logistic regression matches the random forest. The signal is mostly in a few
  columns, so a more complex model did not help.
- Silhouette score is highest at k=2 (0.409); k=4 scores 0.398. I chose k within 3–6 because
  fewer than 3 segments is too coarse to act on. That is a business choice, stated here.
- The model was trained and tested on one dataset. I have not tested it on another company's
  customers, so do not expect the same accuracy elsewhere.

### The business case depends on assumptions
The retention numbers use **assumed** values (offer cost $20, 30% of would-be churners
kept, 12 months of revenue per saved customer). They are placeholders, not campaign results.
Measured on the test set with those assumptions:

| Offer cost | Best plan | Net value of best plan | Net if we contact everyone |
|---|---|---|---|
| $20 | contact top 73% | $76,451 | $69,794 |
| $50 | contact top 40% | $52,311 | $27,524 |
| $100 | contact top 24% | $27,996 | -$42,926 |
| $200 | contact top 12% | $3,479 | -$183,826 |

So the model matters most when offers are expensive. Try your own numbers in the app.

### The app
![App: model tab](docs/app-model.png)
![App: business case tab](docs/app-business.png)

## How it works

```mermaid
flowchart TD
    A[IBM Telco CSV<br/>downloaded on first run] --> B[Clean<br/>blank TotalCharges for new customers = 0]
    B --> C[SQL analysis<br/>SQLite, in memory]
    B --> D[Segmentation<br/>KMeans on tenure, charges, add-ons<br/>churn NOT used]
    B --> E[Stratified train / test split]
    E --> F[Compare models on TRAIN only<br/>5-fold CV vs majority baseline]
    F --> G[Pick best, tune threshold on train,<br/>score test set once]
    G --> H[Business case<br/>rank by risk, net value of offers]
    C --> I[results/metrics.json + docs/dashboard.png]
    D --> I
    G --> I
    H --> I
    I --> J[Streamlit app]
```

Why it is built this way: the test customers are never used to choose the model or the
threshold, and churn is never used to build the segments, so the numbers are not flattering
by accident.

## Setup

You need **Python 3.10 or newer** and about 700 MB of disk (the virtual environment measured 677 MB on Linux). No API keys are needed.
This project uses no keys; if you ever add one, put it in a `.env` file (git ignores it).

### Linux / macOS
```bash
git clone https://github.com/adithyaraghavv/customer-churn-segmentation
cd customer-churn-segmentation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

### Windows (PowerShell)
```powershell
git clone https://github.com/adithyaraghavv/customer-churn-segmentation
cd customer-churn-segmentation
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```
On Windows Command Prompt, activate with `.venv\Scripts\activate.bat` instead.

### Easiest way: `npm run dev`
If you have Node.js 18+ and Python 3.10+, one command does everything (creates `.venv`,
installs the packages the first time, downloads the data, starts the app):
```bash
npm run dev        # app at http://localhost:8501  (Ctrl+C to stop)
npm run analyze    # same as python -m churn
npm run test       # same as python -m pytest
```
There are no Node packages to install; `npm` just runs `scripts/dev.mjs`.

### Run (manual)
```bash
python -m churn          # downloads the data, runs everything, writes results/ and docs/ (~20 s)
streamlit run app.py     # interactive app at http://localhost:8501
python -m pytest         # 30 tests, no internet needed
```

`npm run dev` was tested on Linux only. Tested on Linux with Python 3.13 (pandas 3.1.2, scikit-learn 1.10.0, Streamlit 1.68.0). The
GitHub Actions workflow in `.github/workflows/ci.yml` also runs the tests on Windows, macOS and
Python 3.10, but those runs only exist once the workflow has executed on GitHub.

## Project layout
```
churn/data.py          download + clean the dataset
churn/model.py         model comparison, evaluation, feature importance
churn/segmentation.py  KMeans segments, choice of k, stability check
churn/business.py      cost / benefit of retention offers (assumptions are explicit)
churn/sql_analysis.py  business questions in real SQL
churn/pipeline.py      runs everything once
churn/report.py       draws the dashboard
app.py                 Streamlit app
tests/                 30 tests (synthetic data, no network)
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found (Windows) | Use `py -3` instead, or install Python from python.org and tick "Add to PATH". |
| PowerShell says scripts are disabled | Run `Set-ExecutionPolicy -Scope Process Bypass`, then activate the venv again. |
| `ModuleNotFoundError: No module named 'numpy'` (or pandas, streamlit...) | The install did not finish (for example it was stopped with Ctrl+C). Run `python -m pip install -r requirements-dev.txt` again and wait for `Successfully installed ...`. Make sure the prompt shows `(.venv)`. |
| `ModuleNotFoundError: churn` | Run commands from the repository root (the folder containing `app.py`). |
| Dataset download fails (firewall, proxy, SSL error) | Download the CSV from the URL printed in the error, save it as `data/telco_churn.csv`, and run again. Behind a corporate proxy you may need to set `SSL_CERT_FILE` to your organisation's certificate bundle. |
| `pip install` fails building a package | Upgrade pip (`python -m pip install --upgrade pip`) and use Python 3.10–3.13. |
| Streamlit asks for an email or shows a usage-statistics prompt | Press Enter to skip. To turn it off: `streamlit run app.py --browser.gatherUsageStats false`. |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` |
| App is slow the first time | It downloads the data and trains the models (about 15–20 s), then caches them. |
| Numbers differ slightly from the README | Library versions differ. The README numbers come from the versions listed under Run. |

## Data and licence
The dataset is a public sample published by IBM. It is **not stored in this repository**; the
code downloads it. Check the source repository's licence before redistributing it. The code
here is MIT licensed (see `LICENSE`).
