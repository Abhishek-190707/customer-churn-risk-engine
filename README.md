# E-Commerce Customer Churn & Risk Segmentation Engine

[![CI](https://github.com/Abhishek-190707/customer-churn-risk-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Abhishek-190707/customer-churn-risk-engine/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://customer-churn-risk-engine.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-SQL%20feature%20store-003B57?logo=sqlite&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-TreeSHAP-2E8B57)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Predicts which Olist e-commerce customers will **never buy again**, ranks them into four risk tiers, and explains each prediction with SHAP, all served through an interactive Streamlit dashboard.

**[Live demo](https://customer-churn-risk-engine.streamlit.app)** · [How churn is defined](#how-churn-is-defined) · [Results](#results-at-a-glance) · [Quick start](#quick-start)

![Dashboard overview](assets/dashboard_overview.png)

---

## Why this project

Olist is a Brazilian marketplace where **97.4% of customers never place a second order**. A model that simply predicts "churn" for everyone is 97% accurate and completely useless. The real business question is:

> *With a limited retention budget, which customers should we target, and why are they at risk?*

This project answers that end to end: a relational SQL feature pipeline, an imbalance-aware model benchmark, percentile-based risk tiers instead of a single 0/1 cutoff, and per-customer SHAP reason codes.

## Results at a glance

Evaluated on a held-out test set of **3,250 customers (83 of whom returned)**.

| What we measured | Result | What it means |
| :--- | :---: | :--- |
| Test ROC-AUC (Random Forest) | **0.601** (95% CI 0.54–0.66) | Modest signal: repeat purchase is very hard to predict from one or two past orders |
| Returning customers in the model's **lowest-risk 10%** | **15.7%** | **1.57× better** than random targeting |
| Returning customers in the model's **lowest-risk 20%** | **31.3%** | **1.57× better** than random targeting |
| Returning customers in the model's **lowest-risk 50%** | **62.6%** | **1.25× better** than random targeting |
| Calibration (Brier score) | **0.205 → 0.025** | After Platt scaling, the mean predicted churn is 97.4%, exactly the real rate |

**Takeaway:** the model can't single out individual returners with confidence, but it **ranks** customers usefully. Prioritizing the lowest-risk fifth finds about 1.6× as many future repeat buyers as picking customers at random, and the displayed probabilities are calibrated to reality.

<details>
<summary><b>Model benchmark: 5-fold stratified cross-validation on the training set</b></summary>

| Model | CV ROC-AUC (mean ± std) | Imbalance handling |
| :--- | :---: | :--- |
| **Random Forest** (selected) | **0.574 ± 0.025** | `class_weight="balanced_subsample"` |
| LightGBM | 0.574 ± 0.030 | `class_weight="balanced"` |
| Logistic Regression | 0.559 ± 0.019 | `class_weight="balanced"` |
| XGBoost | 0.554 ± 0.029 | `scale_pos_weight` |

All four models land within 0.02 AUC of each other, well inside the fold-to-fold noise, a sign that the limit is the **information in the features**, not the choice of algorithm.

</details>

## How churn is defined

```mermaid
flowchart LR
    A["<b>Observation window</b><br/>Sep 2016 → Aug 2017<br/>features from delivered orders"] --> B(["<b>Cutoff</b><br/>2017-09-01"])
    B --> C["<b>Outcome window</b><br/>Sep 2017 → Aug 2018<br/>did the customer order again?"]
    C -->|no further order| D["churn = 1"]
    C -->|ordered again| E["churn = 0 (retained)"]
```

* **Unit of analysis:** `customer_unique_id`. Olist issues a new `customer_id` for every order, so the unique ID is the only way to follow one person.
* **Cohort:** 21,665 customers with at least one delivered order before the cutoff.
* **Label:** `churn = 1` if the customer places **no** delivered order between the cutoff and the end of the data (about 12 months).

## Architecture

```mermaid
flowchart TD
    A["Olist CSVs<br/>6 tables"] -->|src/setup_db.py| B[("SQLite<br/>data/churn.db")]
    B -->|"sql/extract_features.sql<br/>multi-CTE + window functions"| C["Customer feature table<br/>1 row per customer"]
    C -->|"src/train.py<br/>CV benchmark + calibration"| D["sklearn Pipeline + calibrator<br/>models/*.joblib"]
    D -->|"validation: tier cutoffs<br/>test: evaluation"| E["metrics.json<br/>test_predictions.csv"]
    D --> F["Streamlit app<br/>app.py"]
    E --> F
```

**Feature engineering highlights**

* **Strictly point-in-time SQL (`sql/extract_features.sql`)**: the cutoff is a bind parameter. Only orders placed, deliveries completed and reviews written **before** the cutoff feed the features; an order still in transit at the cutoff counts as an *open order* instead of leaking its future delivery date.
* **No join fan-out:** payments, items, products and reviews are pre-aggregated per `order_id` before rolling up to the customer. Order cadence comes from a `LAG()` window function, and each customer's main category and payment type are chosen as the most frequent with `ROW_NUMBER()`.
* **Features:** recency, tenure, order count, distinct sellers, spend, freight ratio, installments, voucher use, product weight and photos, review score, bad and written reviews, delivery delay, late deliveries, and open orders at the cutoff.
* **In-pipeline (`src/features.py`)**: `active_span_days`, `orders_per_active_month`, `spend_per_item`, `is_repeat_buyer`. Rare categories are grouped with `OneHotEncoder(min_frequency=25)`.
* **Calibration:** class weighting pushes raw scores toward 50%, so Platt scaling, fitted on the validation set, maps them back to real churn probabilities without changing the ranking.

## Risk tiers

Instead of one 0/1 threshold, customers are bucketed by percentile of risk score (cutoffs fixed on the validation set, then applied to test). Each tier maps to a retention playbook:

| Tier | Risk percentile | Test customers | Predicted churn | Actual churn | Suggested playbook |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 🔴 **Critical** | top 20% | 693 | 98.8% | 98.8% | Win-back voucher + outreach on delivery or review friction |
| 🟠 **High** | 50th–80th | 924 | 98.0% | 97.5% | Category replenishment reminder + free-freight nudge |
| 🟡 **Moderate** | 20th–50th | 989 | 97.1% | 97.4% | Automated cross-sell digest |
| 🟢 **Low** | bottom 20% | 644 | 95.8% | 96.0% | Loyalty perks; avoid unnecessary discounts |

Churn falls steadily from the Critical tier to the Low tier, and the calibrated predictions match the actual rate within about half a percentage point in every tier. Because the overall base rate is so high, every tier is still mostly churners; the tiers are for **prioritizing** spend, not for certainty.

## The dashboard

| Global churn drivers (mean \|SHAP\|) | Per-customer reason codes |
| :---: | :---: |
| ![Top 10 global churn drivers](assets/dashboard_overview_graph.png) | ![Customer inspector with SHAP drivers](assets/shap_drivers.png) |

**What-if simulator:** adjust recency, reviews, delivery delay, installments and spend to see how the risk score and tier respond in real time.

![What-if retention simulator](assets/what_if_simulator.png)

The strongest global drivers are **payment installments**, **recency**, **order velocity** (`orders_per_active_month`) and **tenure**, followed by review score, freight and delivery delay.

## Quick start

Requires Python 3.11+ (developed on 3.12, Windows 11).

```bash
git clone https://github.com/Abhishek-190707/customer-churn-risk-engine.git
cd customer-churn-risk-engine

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

**Just run the dashboard.** The trained model is already in `models/`:

```bash
streamlit run app.py
```

**Rebuild everything from raw data.** The database path defaults to `sqlite:///data/churn.db`; set `DATABASE_URL` in a `.env` file to change it.

```bash
python src/setup_db.py        # download the Olist CSVs (~65 MB) and build data/churn.db
python -m src.train           # CV benchmark, calibration, tier cutoffs -> models/
python -m src.evaluate        # optional: print global SHAP drivers and a sample explanation
streamlit run app.py
```

**Run the tests.** They use a small synthetic database, so they don't need the Olist download:

```bash
pip install -r requirements-dev.txt   # adds pytest, plus seaborn and ipykernel for the notebook
pytest
```

The suite checks that the SQL returns one row per unique customer, that nothing after the cutoff leaks into the features, and that the committed model loads and reproduces its saved predictions. CI runs it on every push.

## Project structure

```text
customer-churn-risk-engine/
├── app.py                      # Streamlit dashboard: tiers, SHAP inspector, what-if simulator
├── sql/
│   └── extract_features.sql    # Multi-CTE feature extraction and churn labelling
├── src/
│   ├── setup_db.py             # Download Olist CSVs, load SQLite, create indexes
│   ├── data_loader.py          # Run the SQL for a given cutoff and return a DataFrame
│   ├── features.py             # In-pipeline feature engineering + Platt calibration
│   ├── risk_tiers.py           # Percentile tiers and retention playbooks
│   ├── train.py                # CV benchmark, calibration, evaluation, model export
│   └── evaluate.py             # TreeSHAP explanations
├── models/
│   ├── churn_pipeline.joblib   # Trained sklearn Pipeline (committed for Streamlit Cloud)
│   ├── calibrator.joblib       # Platt scaler: raw score -> churn probability
│   ├── metrics.json            # CV scores, test metrics, tier cutoffs and summary
│   └── test_predictions.csv    # Held-out predictions used by the dashboard
├── notebooks/
│   └── 01_eda.ipynb            # Exploratory data analysis
├── tests/                      # pytest: SQL uniqueness, point-in-time leakage, model smoke tests
├── assets/                     # README screenshots
├── .github/workflows/ci.yml    # GitHub Actions: run pytest on every push
├── requirements.txt            # Runtime dependencies
└── requirements-dev.txt        # + pytest and notebook tooling
```

## Limitations & next steps

Being upfront about what this model can and can't do:

* **Weak predictive signal.** With a 2.6% repeat rate and mostly one-order histories, ROC-AUC is about 0.60. The test set has only 83 returners, so test metrics are noisy (bootstrap 95% CI for AUC ≈ 0.54–0.66).
* **Cohort selection uses final order status.** Customers enter the cohort via orders with status `delivered` in the final snapshot; a handful of those were still in transit at the cutoff. Their delivery dates no longer leak into features, but the inclusion rule itself relies on the final status.
* **One cutoff date.** Training uses a single snapshot (2017-09-01). The SQL already takes the cutoff as a parameter, so the next step is stacking several rolling cutoffs to multiply the number of returners the model learns from.
* **Ideas to improve signal:** a shorter, more actionable target (repeat purchase within 90 or 180 days), category-level repurchase rates, and seller-quality features.

## Data

[Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce): about 100k orders from 2016–2018, published by Olist under CC BY-NC-SA 4.0. Downloaded automatically by `src/setup_db.py`.

## License

Code is released under the [MIT License](LICENSE). The Olist dataset keeps its own CC BY-NC-SA 4.0 license (see [Data](#data)).
