# What changed and why (plain English, for interviews)

## The problem with the old version
The old notebook invented 5,000 random customers, then defined "churn" with a rule
(`no purchase for 90+ days`, `fewer than 3 purchases`, or `spend under $20`) using columns the
model could also see. The Random Forest simply relearned the rule, so it scored 100%.
That is called **label leakage**: the answer was hidden inside the inputs. 100% on invented data
proves nothing about real customers.

## What I did, and how to explain it

| Change | Why | One-sentence interview answer |
|---|---|---|
| Real data (IBM Telco, 7,043 customers) | Results on random data mean nothing | "I replaced simulated data with a public real-world dataset so the results can be checked." |
| Majority-class baseline | 73.5% of customers stay, so "always say stay" is already 73.5% accurate | "Accuracy is misleading when classes are imbalanced, so I compare against a baseline and use ROC-AUC and PR-AUC." |
| Stratified split + test set used once | Choosing the model or threshold on the test set makes the score optimistic | "I selected the model and threshold using only training data, then scored the held-out set one time." |
| Cross-validation to pick the model | One split can be lucky | "Five-fold CV gives a mean and a spread, and showed logistic regression matches a random forest." |
| Threshold tuned for F1 on training data | The default 0.5 misses most churners when churn is rare | "I tuned the cut-off on out-of-fold predictions, which raised recall to 0.72." |
| Segments built without the churn column | Otherwise segment churn rates would be circular | "Churn is not an input to the clustering, so each segment's churn rate is independent evidence." |
| Silhouette scores and bootstrap stability for k | The old code hard-coded 4 clusters and had a labelling bug ("Segment 1.0") | "I report silhouette for k=2..8, and chose k=4 within a business range of 3 to 6; segments are 0.94 stable under resampling." |
| Segment names generated from data | Hard-coded names like "Champions" were guesses | "Names come from each cluster's averages, and the code guarantees they are unique." |
| Business layer with explicit assumptions | A model is only useful if it changes a decision | "I ranked customers by risk and computed the net value of offers. The result depends on the assumed offer cost, and I show how." |
| Real SQL (SQLite) | The old "SQL-style" code was pandas | "The business questions are actual SQL queries run on an in-memory database." |
| Code moved from notebook to package, 30 tests, CI | Notebook code is hard to test and reuse | "The logic is in tested modules; CI runs the tests on Linux, Windows and macOS." |
| Streamlit app, `requirements.txt` fixed | The old `app.py` was the notebook pasted in, and `requirements.txt` contained Python code | "A working app with sliders for the business assumptions." |
| Removed brand/agency claims (GALE, Starbucks, Uber, Delta, Hard Rock) | The data was simulated, so these read as implied client work | "The README now says exactly what the project is: public data, no client." |

## Honest limits (say these before an interviewer asks)
- One public dataset; no test on other companies' customers.
- The business numbers use assumed costs, not real campaign results.
- A simple model did as well as a complex one.
- k=2 had the best silhouette score; k=4 was a business choice.
- The old notebook, `app.py` and dashboard were deleted; they stay in git history.
