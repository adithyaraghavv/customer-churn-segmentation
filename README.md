# Customer Segmentation & Churn Prediction

**Which customers are about to leave, which groups of customers are alike, and is it worth
paying to keep them?** This project answers all three using 7,043 real (public) telecom
customers. It is a classical machine-learning pipeline with an interactive web app.
It uses **no AI/LLM service, no API keys and costs nothing**.

![Full dashboard](docs/screenshots/05-full-dashboard.png)

## Contents
1. [What you get](#1-what-you-get)
2. [Quick start (5 steps)](#2-quick-start-5-steps)
3. [Using the app, tab by tab](#3-using-the-app-tab-by-tab)
4. [How it works behind the scenes](#4-how-it-works-behind-the-scenes)
5. [Results](#5-results-measured-by-running-the-code)
6. [Setup in detail (Windows, Mac, Linux)](#6-setup-in-detail)
7. [Project layout](#7-project-layout)
8. [Troubleshooting](#8-troubleshooting)
9. [Limits and honest notes](#9-limits-and-honest-notes)
10. [Glossary](#10-glossary-plain-english)

---

## 1. What you get

| Part | What it does |
|---|---|
| **Churn model** | Gives every customer a probability (0 to 1) of leaving. Compared against a "always say stays" baseline. |
| **Segments** | Groups customers into 4 types (for example "Short tenure, high spend") and shows how often each type churns. |
| **SQL analysis** | Real SQL queries (SQLite) such as churn rate by contract type. |
| **Business case** | Ranks customers by risk and calculates whether a retention offer pays off, using costs you can change with sliders. |
| **Web app** | Five tabs to explore all of the above. |
| **Tests + CI** | 30 automated tests, run on Linux, Windows and macOS by GitHub Actions. |

## 2. Quick start (5 steps)

**Needs:** [Git](https://git-scm.com), [Python 3.10+](https://www.python.org/downloads/) (on Windows tick "Add python.exe to PATH") and [Node.js 18+](https://nodejs.org). About 700 MB of disk and an internet connection for the first run.

**Step 1. Get the code**
```bash
git clone https://github.com/adithyaraghavv/customer-churn-segmentation.git
cd customer-churn-segmentation
```

**Step 2. Start the app**
```bash
npm run dev
```
The first run takes a few minutes: it creates a private Python environment (`.venv`),
installs the packages, downloads the dataset, and trains the models. Do not press Ctrl+C
until you see:
```
  You can now view your Streamlit app in your browser.
  Local URL: http://localhost:8501
```

**Step 3. Open the app** at <http://localhost:8501> in your browser.

**Step 4. Click through the five tabs** (see [section 3](#3-using-the-app-tab-by-tab)).

**Step 5. Stop it** with `Ctrl+C` in the terminal.

Other commands (all work the same on Windows, Mac and Linux):
```bash
npm run analyze   # run the whole analysis without the app; writes results/ and docs/dashboard.png
npm run test      # run the 30 tests (no internet needed); ends with "30 passed"
npm run setup     # only create the environment and install packages
```
There are no Node packages to install. `npm` just runs `scripts/dev.mjs`.

Prefer not to use Node? See the [manual setup](#6-setup-in-detail).

## 3. Using the app, tab by tab

The sidebar on the left has three **business assumption** sliders. They only affect the
*Business case* tab.

### Tab 1: Model. How good are the predictions?
![Model tab](docs/screenshots/01-model.png)
- The four numbers are scores on **1,409 customers the model never saw while training**.
- **ROC-AUC 0.842**: if you pick one customer who left and one who stayed, the model gives the leaver the higher risk about 84% of the time (0.5 would be guessing).
- The table compares three models using cross-validation. The "majority baseline" always predicts "stays" and scores 0.5.
- The bar chart shows what drives churn. **Tenure** is by far the biggest factor.

### Tab 2: Segments. Who are our customers?
![Segments tab](docs/screenshots/02-segments.png)
- Customers are grouped by tenure, monthly charges and number of add-on services.
- Compare `churn_rate`: "Short tenure, high spend" customers leave 47.4% of the time, "Long tenure, low spend" only 4.4%.
- The second table is a real SQL query: month-to-month contracts churn at 42.7%, two-year contracts at 2.8%.

### Tab 3: At-risk customers. Who should we call first?
![At-risk tab](docs/screenshots/03-at-risk.png)
- The customers the model thinks are most likely to leave, highest risk first.
- Use the slider to show more or fewer, and **Download as CSV** to hand the list to a team.

### Tab 4: Business case. Is it worth it?
![Business case tab](docs/screenshots/04-business-case.png)
- Drag the sliders: cost of one offer, how many would-be leavers the offer keeps, and how many months of revenue a saved customer is worth.
- The app finds how many top-risk customers to contact for the best net value, and compares it with contacting everyone or contacting the same number at random.
- **These costs are assumptions, not real campaign results.**

### Tab 5: Full dashboard. Everything at once
The picture at the top of this README, plus the four SQL result tables.

## 4. How it works behind the scenes

### 4.1 Big picture
```mermaid
flowchart LR
    U["You run: npm run dev"] --> S["Script prepares the environment"]
    S --> A["Streamlit app starts"]
    A --> D["Dataset loaded or downloaded"]
    D --> P["Analysis pipeline runs once"]
    P --> C["Results cached in memory"]
    C --> T["Five tabs show the results"]
    SL["You move a slider"] --> B["Only the business numbers are recalculated"]
    C --> B
    B --> T
```
This is a pipeline, not an AI agent: every step is ordinary code you can read and test.

### 4.2 What `npm run dev` does
```mermaid
flowchart TD
    A["npm run dev"] --> B["scripts/dev.mjs"]
    B --> C{"Is .venv present?"}
    C -- "no" --> D["Find Python 3.10+ and create .venv"]
    C -- "yes" --> E
    D --> E{"Did requirements change since the last install?"}
    E -- "yes or first run" --> F["pip install -r requirements-dev.txt"]
    E -- "no" --> G
    F --> G["Save a fingerprint of requirements-dev.txt in .venv"]
    G --> H["Start: python -m streamlit run app.py"]
```
The fingerprint is why the second `npm run dev` starts in seconds: nothing is reinstalled
unless `requirements-dev.txt` changed. An interrupted install saves no fingerprint, so the
next run installs again.

### 4.3 The analysis pipeline (`churn/pipeline.py`)
```mermaid
flowchart TD
    A["data.py: load CSV, download if missing"] --> B["data.py: clean<br/>blank TotalCharges for new customers becomes 0<br/>Churn Yes/No becomes 1/0"]
    B --> C["sql_analysis.py: 4 SQL queries"]
    B --> D["segmentation.py: KMeans on tenure, charges, add-ons<br/>churn is NOT used"]
    B --> E["model.py: stratified 80/20 split"]
    E --> F["TRAIN 80 percent<br/>5-fold cross-validation of 3 models"]
    E --> G["TEST 20 percent<br/>kept aside until the very end"]
    F --> H["Pick the best model by CV score"]
    H --> I["Tune the decision threshold on training predictions only"]
    I --> J["Score the TEST set once"]
    G --> J
    J --> K["Permutation importance: which columns matter"]
    J --> L["business.py: rank by risk, net value of offers"]
    C --> M["results dict"]
    D --> M
    K --> M
    L --> M
    M --> N["results/metrics.json, segments.csv, docs/dashboard.png, the app"]
```

### 4.4 Step by step, in plain English
1. **Load and clean.** Download the IBM Telco CSV (first run only) and fix the one known quirk: 11 new customers have a blank `TotalCharges`, which really means $0 billed so far.
2. **Split.** Set aside 20% of customers as a **test set**. The model never sees them while learning or while being chosen. "Stratified" means both parts keep the same 26.5% churn rate.
3. **Compare models fairly.** Three models are scored with 5-fold cross-validation on the 80% training part only: an "always stays" baseline, logistic regression, and a random forest.
4. **Pick a decision threshold.** A model outputs a probability. The cut-off for "will churn" is tuned on training predictions (0.33), which catches more real churners than the default 0.5.
5. **Test once.** The chosen model scores the test customers one time. Those are the numbers you see.
6. **Explain it.** Permutation importance shuffles one column at a time and measures how much the score drops, so you can see what drives churn.
7. **Segment.** KMeans groups customers by tenure, charges and add-ons. Churn is deliberately **not** used, so each segment's churn rate is independent evidence. The number of groups is chosen with the silhouette score (within 3 to 6), and checked for stability by re-clustering 10 resampled copies of the data.
8. **Answer business questions with SQL.** The data is loaded into an in-memory SQLite table and four queries run on it.
9. **Business case.** Customers are sorted from highest to lowest risk. For each one contacted, the app adds the expected benefit (offer keeps a would-be churner) and subtracts the offer cost. The best stopping point is where the running total peaks.

### 4.5 What happens when you move a slider
```mermaid
sequenceDiagram
    participant You
    participant Browser
    participant App as Streamlit app.py
    participant Cache as In-memory cache
    You->>Browser: Open localhost:8501
    Browser->>App: Request page
    App->>Cache: Analysis already computed?
    Cache-->>App: No on first visit
    App->>App: Download, clean, train, segment, query (about 15 to 20 s)
    App->>Cache: Store results
    App-->>Browser: Render five tabs
    You->>Browser: Move offer cost slider
    Browser->>App: Rerun script
    App->>Cache: Get stored results
    Cache-->>App: Model, segments, scored test customers
    App->>App: Recalculate business curve only
    App-->>Browser: Updated Business case tab
```
The models are **not retrained** when you move a slider. Only the cheap business
calculation reruns, so the tab updates instantly.

### 4.6 Why it is built this way
| Design choice | Reason |
|---|---|
| Test set used once | If you pick the model or threshold using the test set, the score is flattering by accident. |
| Baseline model | 73.5% of customers stay, so "always stays" is already 73.5% accurate. Accuracy alone would mislead. |
| Churn not used for segments | Otherwise each segment's churn rate would be circular. |
| Assumptions in a named class (`Assumptions`) | The business result depends entirely on them, so they are visible and adjustable. |
| Seeds fixed (42) | Re-running gives identical numbers. |

## 5. Results (measured by running the code)

Written by `npm run analyze` to [`results/metrics.json`](results/metrics.json) and
[`results/segments.csv`](results/segments.csv).

```
Customers: 7,043  churn rate: 26.5%
Best model: logistic_regression  (threshold 0.33)
Held-out test: ROC-AUC 0.842  PR-AUC 0.634  precision 0.54  recall 0.72
Majority baseline: accuracy 0.735  ROC-AUC 0.500
```

| What | Result |
|---|---|
| Data | 7,043 customers, 26.5% churned |
| Evaluation | 80/20 stratified split; models compared by 5-fold CV on training data; test set (1,409) used once |
| Best model | Logistic regression (CV ROC-AUC 0.846; random forest 0.845; baseline 0.500) |
| Held-out test | ROC-AUC **0.842**, PR-AUC 0.634 (baseline 0.265), precision 0.54, recall 0.72 |
| Main drivers | tenure, internet service type, contract type, monthly charges |
| Segments | 4; churn from 4.4% to 47.4%; stability (adjusted Rand index) 0.94 |
| SQL | Month-to-month 42.7% churn, one-year 11.3%, two-year 2.8% |

### Business case (with the ASSUMED costs: 30% saved, 12 months of revenue)
| Offer cost | Best plan | Net value of best plan | Net if we contact everyone |
|---|---|---|---|
| $20 | contact top 73% | $76,451 | $69,794 |
| $50 | contact top 40% | $52,311 | $27,524 |
| $100 | contact top 24% | $27,996 | -$42,926 |
| $200 | contact top 12% | $3,479 | -$183,826 |

The model matters most when offers are expensive. At $20 contacting nearly everyone works almost as well.

## 6. Setup in detail

You need **Python 3.10 or newer**. No API keys are needed. (If you ever add one, put it in
a `.env` file, which git ignores.)

### With npm (easiest, any system)
See [Quick start](#2-quick-start-5-steps).

### Manual: Linux / macOS
```bash
git clone https://github.com/adithyaraghavv/customer-churn-segmentation.git
cd customer-churn-segmentation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m churn            # analysis, about 20 s
streamlit run app.py       # app
python -m pytest           # tests
```

### Manual: Windows (PowerShell)
```powershell
git clone https://github.com/adithyaraghavv/customer-churn-segmentation.git
cd customer-churn-segmentation
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m churn
streamlit run app.py
python -m pytest
```
In Command Prompt, activate with `.venv\Scripts\activate.bat`. Your prompt should start with `(.venv)`.

### VS Code
Open the folder (`code .`), press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, and pick the one inside `.venv`. Then run the commands above in VS Code's terminal.

### Tested on
`npm run dev`, the manual steps and the tests were run on Linux with Python 3.13 (pandas 3.1.2, scikit-learn 1.10.0, Streamlit 1.68.0). GitHub Actions ran the 30 tests on Ubuntu (Python 3.10 and 3.12), Windows and macOS (3.12), and all passed for the commit that added `npm run dev`; see the Actions tab for the current status. I have not run `npm run dev` itself on Windows or macOS.

## 7. Project layout
```
churn/data.py          download + clean the dataset
churn/model.py         model comparison, evaluation, feature importance
churn/segmentation.py  KMeans segments, choice of k, stability check
churn/business.py      cost / benefit of retention offers (assumptions are explicit)
churn/sql_analysis.py  business questions in real SQL (SQLite)
churn/pipeline.py      runs everything once
churn/report.py        draws the dashboard
churn/__main__.py      command line: python -m churn
app.py                 Streamlit app
scripts/dev.mjs        what npm run dev / setup / analyze / test run
tests/                 30 tests on synthetic data, no network
results/               metrics.json and segments.csv from a real run
docs/                  dashboard and app screenshots
CHANGES.md             what changed and why, with interview answers
```

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `npm` or `node` not recognized | Install Node.js 18+ from nodejs.org, then open a **new** terminal. |
| `python` not found (Windows) | Use `py -3`, or reinstall Python and tick "Add python.exe to PATH". |
| PowerShell says scripts are disabled | Run `Set-ExecutionPolicy -Scope Process Bypass`, then try again. |
| `ModuleNotFoundError: No module named 'numpy'` (or pandas, streamlit) | The install did not finish (for example it was stopped with Ctrl+C). Run `npm run setup`, or `python -m pip install -r requirements-dev.txt`, and wait for it to complete. Check the prompt shows `(.venv)`. |
| `ModuleNotFoundError: churn` | Run commands from the repository root (the folder containing `app.py`). |
| Dataset download fails (firewall, proxy, SSL error) | Download the CSV from the URL in the error, save it as `data/telco_churn.csv`, run again. Behind a corporate proxy you may need to set `SSL_CERT_FILE` to your organisation's certificate bundle. |
| `pip install` fails building a package | `python -m pip install --upgrade pip`, and use Python 3.10 to 3.13 if your newest Python has no wheels yet. |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` |
| Streamlit asks for an email | Press Enter to skip, or use `--browser.gatherUsageStats false`. |
| App is slow the first time | It downloads the data and trains the models (15 to 20 s), then caches them. |
| Numbers differ slightly from this README | Library versions differ. The README numbers come from the versions listed under "Tested on". |
| Want to start over | Delete the `.venv` folder and run `npm run dev` again. |

## 9. Limits and honest notes
- It uses **one public dataset**; I have not tested it on another company's customers, so do not expect the same accuracy elsewhere.
- **The business numbers use assumed costs**, not real campaign results.
- A simple logistic regression matches the random forest; the extra complexity did not help.
- Silhouette is highest at k=2 (0.409); k=4 scores 0.398. I chose k within 3 to 6 because fewer than 3 groups is too coarse to act on. That is a business choice.
- The customer IDs shown in the app come from the public dataset.
- Data and licence: the dataset is a public sample published by IBM. It is **not stored in this repository**; the code downloads it. Check the source's licence before redistributing it. The code here is MIT licensed (see `LICENSE`).

## 10. Glossary (plain English)
| Term | Meaning |
|---|---|
| **Churn** | A customer leaving the service. |
| **Tenure** | How many months someone has been a customer. |
| **Baseline** | A deliberately dumb model ("always says stays"). A real model must beat it. |
| **Train / test split** | Learn on one part of the data, judge on a part the model never saw. |
| **Cross-validation** | Repeating the train/judge cycle on different slices to see how stable a score is. |
| **ROC-AUC** | 0.5 = guessing, 1.0 = perfect. How well the model ranks leavers above stayers. |
| **PR-AUC** | Like ROC-AUC but more honest when the thing you look for is rare. The baseline here is 0.265. |
| **Precision** | Of customers flagged as leaving, the share who really left. |
| **Recall** | Of customers who really left, the share we flagged. |
| **Threshold** | The probability above which we call someone "will churn". |
| **KMeans** | A method that groups similar rows together without being told the answer. |
| **Silhouette score** | How cleanly separated the groups are (higher is better). |
| **Permutation importance** | Shuffle one column and see how much worse the model gets. |
| **Label leakage** | When the answer hides inside the inputs. It made the first version of this project show a fake 100% accuracy. |
