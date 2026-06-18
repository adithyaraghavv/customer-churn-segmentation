# Customer Segmentation & Churn Prediction System

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat&logoColor=white)

A complete marketing analytics system that segments customers and predicts churn — the kind of analysis used by agencies for brands like **Starbucks, Uber, Delta, and Hard Rock**.

---

## Problem Statement

Marketing agencies and brands face a critical challenge:
- Which customers are about to **leave (churn)**?
- Which customers are the **most valuable**?
- Where should the **marketing budget** be focused?

This project solves all three using machine learning.

---

## How It Works

```
Raw Customer Data (5000 customers)
          |
  SQL-Style Business Analysis
          |
  ________|________
 |                 |
 v                 v
KMeans          Random Forest
Clustering      Churn Prediction
(Segmentation)  (Probability)
 |                 |
 |_________________|
          |
  Business Dashboard + Insights
  Revenue at Risk + Recommendations
```

---

## Dashboard Preview

![Customer Segmentation Dashboard](dashboard.png)

---

## Key Features

- **Customer Segmentation** — KMeans clustering groups customers into 4 actionable segments based on RFM behaviour
- **Churn Prediction** — Random Forest classifier predicts churn with high accuracy
- **SQL-Style Analysis** — Business queries to identify high-value customers at risk
- **Visual Dashboard** — 4-chart executive dashboard for non-technical stakeholders
- **Revenue Impact** — Calculates exact monthly revenue at risk from churning customers

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core programming language |
| Scikit-learn | KMeans clustering + Random Forest |
| Pandas | Data manipulation and SQL-style queries |
| NumPy | Numerical computations |
| Matplotlib | Business dashboard visualization |
| StandardScaler | Feature normalization before clustering |

---

## Customer Segments

| Segment | Characteristics | Business Action |
|---------|----------------|-----------------|
| Champions | High spend, high frequency, long tenure | VIP rewards, brand ambassadors |
| Loyal Customers | Long tenure, consistent purchasing | Loyalty upgrades, early access |
| At Risk | Decreasing recency and frequency | Win-back campaigns, discounts |
| Lost Customers | Low frequency, low spend, inactive | Re-engagement emails, surveys |

---

## Model Performance

The Random Forest churn prediction model evaluates on:

- **Precision** — Of all predicted churners, how many actually churned?
- **Recall** — Of all actual churners, how many did we catch? *(most important metric)*
- **F1-Score** — Balance between Precision and Recall
- **Feature Importance** — Which factors drive churn the most?

---

## SQL Analysis Included

```sql
-- Average profile of churned vs active customers
SELECT churn_status,
       AVG(monthly_spend),
       AVG(tenure_months),
       COUNT(customer_id)
FROM customers
GROUP BY churn_status;

-- High value customers at risk
SELECT customer_id, monthly_spend, last_purchase_days
FROM customers
WHERE monthly_spend > 200 AND churn = 1;
```

---

## Run Locally (VS Code)

### 1. Install VS Code Extensions

- **Python** (Microsoft)
- **Jupyter** (Microsoft)

### 2. Clone and Open

```bash
git clone https://github.com/adithyaraghavv/customer-churn-segmentation.git
cd customer-churn-segmentation
code .
```

### 3. Set Up Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows (PowerShell)**
```powershell
venv\Scripts\activate
```

> If you get an execution policy error, run this once first:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

**Mac / Linux**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run

**As a Python script:**
```bash
python app.py
```

**As a Jupyter Notebook:**

Open `customer_churn_segmentation.ipynb` in VS Code, select the `venv` kernel from the top-right, and run cells with `Shift+Enter`.

### Output Files Generated

| File | Description |
|------|-------------|
| `dashboard.png` | 6-panel business dashboard |
| `model.pkl` | Saved Random Forest model |
| `customers_with_segments.csv` | Full dataset with segments and churn scores |

---

## Business Impact

This system directly enables:
- Targeted retention campaigns for At Risk customers
- VIP programs for Champions to increase loyalty
- Re-engagement sequences for Lost customers
- Data-driven budget allocation across segments
- Early warning system before customers actually churn

---

## Real World Application

This type of analysis is used by marketing agencies like **GALE** for brands including:

| Brand | Use Case |
|-------|---------|
| Starbucks | Rewards program segmentation |
| Uber | Rider retention campaigns |
| Delta | SkyMiles loyalty tiers |
| Hard Rock | VIP customer identification |

---

## Project Structure

```
customer-churn-segmentation/
├── customer_churn_segmentation.ipynb   # Main notebook with all code and outputs
├── app.py                              # Standalone Python script
├── dashboard.png                       # Generated business dashboard
├── requirements.txt                    # Python dependencies
└── README.md                          # Project documentation
```

---

## Author

**Adithya Raghav V** — AI & Data Engineer

- GitHub: [github.com/adithyaraghavv](https://github.com/adithyaraghavv)
- LinkedIn: [linkedin.com/in/adithya-raghav-v](https://linkedin.com/in/adithya-raghav-v)
